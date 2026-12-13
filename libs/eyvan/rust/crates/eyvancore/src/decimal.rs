// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Exact IBM General Decimal Arithmetic (`ROUND_HALF_EVEN`, configurable `prec`)
//! matching Python's `decimal.Decimal`.
//!
//! Uses a compact 24-byte stack-only `Small` fast path for common values (up to 38
//! significant digits, covering standard `prec = 28` with zero heap allocation),
//! falling back transparently to base-`10^9` `BigDec` for arbitrary precision (such as
//! Eyvan's `prec = 2048` federated quota/budget arithmetic), plus `PosInf` for
//! `Decimal("Infinity")` in `dominant_share`.

use std::cmp::Ordering;
use std::fmt::{self, Write as _};

const BASE: u64 = 1_000_000_000;
const BASE_U32: u32 = 1_000_000_000;
const BASE_DIGITS: usize = 9;

const POW10_U32: [u32; 10] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

const POW10_U128: [u128; 39] = {
    let mut t = [1u128; 39];
    let mut i = 1;
    while i < 39 {
        t[i] = t[i - 1] * 10;
        i += 1;
    }
    t
};

#[inline]
const fn split_i128(v: i128) -> (u64, u64) {
    let u = v as u128;
    (u as u64, (u >> 64) as u64)
}

#[inline]
const fn join_i128(lo: u64, hi: u64) -> i128 {
    (((hi as u128) << 64) | (lo as u128)) as i128
}

#[inline]
fn digits_u32(v: u32) -> usize {
    if v == 0 {
        1
    } else {
        v.ilog10() as usize + 1
    }
}

#[inline]
fn digits_u128(v: u128) -> usize {
    if v == 0 {
        return 1;
    }
    let bits = 128 - v.leading_zeros() as usize;
    let d = ((bits * 1233) >> 12) + 1;
    if d < 39 && v >= POW10_U128[d] {
        d + 1
    } else if d > 1 && v < POW10_U128[d - 1] {
        d - 1
    } else {
        d
    }
}

/// Arbitrary-precision decimal: `(-1)^neg * (sum limbs[i] * 10^(9*i)) * 10^exp`.
/// Invariant: top limb is non-zero; zero has empty `limbs`.
#[derive(Clone, Debug)]
pub struct BigDec {
    neg: bool,
    limbs: Vec<u32>,
    exp: i64,
}

impl BigDec {
    fn from_u128(neg: bool, mut v: u128, exp: i64) -> Self {
        let mut limbs = Vec::new();
        while v > 0 {
            limbs.push((v % BASE as u128) as u32);
            v /= BASE as u128;
        }
        Self {
            neg: !limbs.is_empty() && neg,
            limbs,
            exp,
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn num_digits(&self) -> usize {
        limbs_num_digits(&self.limbs)
    }

    fn adjusted_exp(&self) -> i64 {
        self.exp + (self.num_digits() as i64) - 1
    }

    fn into_dec(self) -> Dec {
        if let Ok(exp32) = i32::try_from(self.exp) {
            if self.limbs.is_empty() {
                return Dec::small(0, exp32);
            }
            if let Some(mag) = limbs_to_u128(&self.limbs) {
                if mag <= i128::MAX as u128 {
                    let coeff = if self.neg {
                        -(mag as i128)
                    } else {
                        mag as i128
                    };
                    return Dec::small(coeff, exp32);
                }
            }
        }
        Dec::Big(Box::new(self))
    }
}

fn trim_limbs(limbs: &mut Vec<u32>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn limbs_num_digits(limbs: &[u32]) -> usize {
    match limbs.last() {
        None => 1,
        Some(&top) => (limbs.len() - 1) * BASE_DIGITS + digits_u32(top),
    }
}

fn limbs_to_u128(limbs: &[u32]) -> Option<u128> {
    if limbs.len() > 5 {
        return None;
    }
    let mut acc = 0u128;
    for &limb in limbs.iter().rev() {
        acc = acc.checked_mul(BASE as u128)?.checked_add(limb as u128)?;
    }
    Some(acc)
}

fn cmp_limbs(a: &[u32], b: &[u32]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        a.iter()
            .rev()
            .zip(b.iter().rev())
            .find_map(|(la, lb)| match la.cmp(lb) {
                Ordering::Equal => None,
                ord => Some(ord),
            })
            .unwrap_or(Ordering::Equal)
    })
}

fn add_limbs(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u64;
    for i in 0..n {
        let sum = carry + *a.get(i).unwrap_or(&0) as u64 + *b.get(i).unwrap_or(&0) as u64;
        if sum >= BASE {
            out.push((sum - BASE) as u32);
            carry = 1;
        } else {
            out.push(sum as u32);
            carry = 0;
        }
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

/// Assumes `a >= b`.
fn sub_limbs(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, &la) in a.iter().enumerate() {
        let diff = la as i64 - *b.get(i).unwrap_or(&0) as i64 - borrow;
        if diff < 0 {
            out.push((diff + BASE as i64) as u32);
            borrow = 1;
        } else {
            out.push(diff as u32);
            borrow = 0;
        }
    }
    trim_limbs(&mut out);
    out
}

fn add_one_limbs(limbs: &mut Vec<u32>) {
    for limb in limbs.iter_mut() {
        let sum = *limb as u64 + 1;
        if sum >= BASE {
            *limb = (sum - BASE) as u32;
        } else {
            *limb = sum as u32;
            return;
        }
    }
    limbs.push(1);
}

fn mul_limbs_u32(a: &[u32], m: u32) -> Vec<u32> {
    if a.is_empty() || m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return a.to_vec();
    }
    let m64 = m as u64;
    let mut out = Vec::with_capacity(a.len() + 1);
    let mut carry = 0u64;
    for &limb in a {
        let prod = limb as u64 * m64 + carry;
        out.push((prod % BASE) as u32);
        carry = prod / BASE;
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

fn mul_limbs(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &la) in a.iter().enumerate() {
        let la64 = la as u64;
        let mut carry = 0u64;
        for (j, &lb) in b.iter().enumerate() {
            let prod = out[i + j] as u64 + la64 * lb as u64 + carry;
            out[i + j] = (prod % BASE) as u32;
            carry = prod / BASE;
        }
        let mut idx = i + b.len();
        while carry > 0 {
            let sum = out[idx] as u64 + carry;
            out[idx] = (sum % BASE) as u32;
            carry = sum / BASE;
            idx += 1;
        }
    }
    trim_limbs(&mut out);
    out
}

fn mul_pow10_limbs(a: &[u32], k: usize) -> Vec<u32> {
    if a.is_empty() || k == 0 {
        return a.to_vec();
    }
    let whole_limbs = k / BASE_DIGITS;
    let factor = POW10_U32[k % BASE_DIGITS];
    let mut out = Vec::with_capacity(whole_limbs + a.len() + 1);
    out.resize(whole_limbs, 0);
    if factor == 1 {
        out.extend_from_slice(a);
    } else {
        let f64 = factor as u64;
        let mut carry = 0u64;
        for &limb in a {
            let prod = limb as u64 * f64 + carry;
            out.push((prod % BASE) as u32);
            carry = prod / BASE;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
    }
    out
}

fn div_rem_limbs_u32(a: &[u32], d: u32) -> (Vec<u32>, u32) {
    debug_assert!(d > 0);
    if a.is_empty() {
        return (Vec::new(), 0);
    }
    let d64 = d as u64;
    let mut q = vec![0u32; a.len()];
    let mut rem = 0u64;
    for i in (0..a.len()).rev() {
        let cur = rem * BASE + a[i] as u64;
        q[i] = (cur / d64) as u32;
        rem = cur % d64;
    }
    trim_limbs(&mut q);
    (q, rem as u32)
}

/// Long division in base `10^9`, returning `(quotient, remainder)`.
fn div_rem_limbs(num: &[u32], den: &[u32]) -> (Vec<u32>, Vec<u32>) {
    debug_assert!(!den.is_empty());
    if cmp_limbs(num, den) == Ordering::Less {
        return (Vec::new(), num.to_vec());
    }
    if den.len() == 1 {
        let (q, r) = div_rem_limbs_u32(num, den[0]);
        return (q, if r == 0 { Vec::new() } else { vec![r] });
    }

    let mut q = vec![0u32; num.len()];
    let mut rem: Vec<u32> = Vec::with_capacity(den.len() + 1);
    for i in (0..num.len()).rev() {
        if !rem.is_empty() || num[i] != 0 {
            rem.insert(0, num[i]);
        }
        if cmp_limbs(&rem, den) == Ordering::Less {
            continue;
        }
        let (mut lo, mut hi) = (1u32, BASE_U32 - 1);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if cmp_limbs(&mul_limbs_u32(den, mid), &rem) != Ordering::Greater {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        rem = sub_limbs(&rem, &mul_limbs_u32(den, lo));
        q[i] = lo;
    }
    trim_limbs(&mut q);
    trim_limbs(&mut rem);
    (q, rem)
}

fn limbs_is_odd(limbs: &[u32]) -> bool {
    limbs.first().is_some_and(|&low| low & 1 == 1)
}

/// Round `(neg, limbs, exp)` to `prec` significant digits using `ROUND_HALF_EVEN`.
fn round_limbs_to_prec(neg: bool, mut limbs: Vec<u32>, mut exp: i64, prec: usize) -> BigDec {
    trim_limbs(&mut limbs);
    if limbs.is_empty() {
        return BigDec {
            neg: false,
            limbs,
            exp,
        };
    }
    let d = limbs_num_digits(&limbs);
    if d <= prec {
        return BigDec { neg, limbs, exp };
    }
    let drop = d - prec;
    let whole_limbs = drop / BASE_DIGITS;
    let sub_digits = drop % BASE_DIGITS;

    let (mut q, guard, sticky) = if sub_digits == 0 {
        let top_dropped = limbs[whole_limbs - 1];
        let guard = top_dropped / 100_000_000;
        let sticky = (top_dropped % 100_000_000 != 0)
            || limbs[..whole_limbs - 1].iter().any(|&limb| limb != 0);
        (limbs[whole_limbs..].to_vec(), guard, sticky)
    } else {
        let div = POW10_U32[sub_digits];
        let half_div = POW10_U32[sub_digits - 1];
        let (q_shifted, rem_part) = div_rem_limbs_u32(&limbs[whole_limbs..], div);
        let guard = rem_part / half_div;
        let sticky =
            (rem_part % half_div != 0) || limbs[..whole_limbs].iter().any(|&limb| limb != 0);
        (q_shifted, guard, sticky)
    };

    exp += drop as i64;
    if guard > 5 || (guard == 5 && (sticky || limbs_is_odd(&q))) {
        add_one_limbs(&mut q);
        if limbs_num_digits(&q) > prec {
            (q, _) = div_rem_limbs_u32(&q, 10);
            exp += 1;
        }
    }
    BigDec {
        neg: !q.is_empty() && neg,
        limbs: q,
        exp,
    }
}

fn limbs_to_digit_string(limbs: &[u32]) -> String {
    let Some((&top, rest)) = limbs.split_last() else {
        return "0".to_string();
    };
    let mut s = String::with_capacity(limbs.len() * BASE_DIGITS);
    let _ = write!(s, "{top}");
    for &limb in rest.iter().rev() {
        let _ = write!(s, "{limb:09}");
    }
    s
}

/// Format `(neg, digits, exp)` using IBM `to-scientific-string` (matching Python `str(Decimal)`).
fn format_sci(neg: bool, digits: &str, exp: i64) -> String {
    let adj = exp + (digits.len() as i64) - 1;
    let mut out = String::with_capacity(digits.len() + 16);
    if neg {
        out.push('-');
    }
    if exp <= 0 && adj >= -6 {
        if exp == 0 {
            out.push_str(digits);
        } else if adj >= 0 {
            let split = (digits.len() as i64 + exp) as usize;
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
        } else {
            out.push_str("0.");
            for _ in 0..(-adj - 1) {
                out.push('0');
            }
            out.push_str(digits);
        }
    } else {
        if digits.len() == 1 {
            out.push_str(digits);
        } else {
            out.push_str(&digits[..1]);
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(
            out,
            "E{}{}",
            if adj >= 0 { '+' } else { '-' },
            adj.unsigned_abs()
        );
    }
    out
}

/// Exact decimal value with IEEE 754 / Python `decimal.Decimal` semantics.
///
/// Stores the `Small` 128-bit coefficient as `(lo, hi)` `u64` words so `Dec` stays
/// 24 bytes (8-byte aligned) instead of 32 bytes (16-byte aligned).
#[derive(Clone, Debug)]
pub enum Dec {
    /// Inline fixed-point `coeff * 10^exp` (stack-only fast path).
    Small { lo: u64, hi: u64, exp: i32 },
    /// Arbitrary-precision fallback for `prec > 28` or huge magnitudes/exponents.
    Big(Box<BigDec>),
    /// Positive infinity (`Decimal("Infinity")`).
    PosInf,
}

impl Dec {
    pub const ZERO: Self = Self::Small {
        lo: 0,
        hi: 0,
        exp: 0,
    };
    pub const ONE: Self = Self::Small {
        lo: 1,
        hi: 0,
        exp: 0,
    };

    #[inline]
    const fn small(coeff: i128, exp: i32) -> Self {
        let (lo, hi) = split_i128(coeff);
        Self::Small { lo, hi, exp }
    }

    #[inline]
    const fn as_small(&self) -> Option<(i128, i32)> {
        match *self {
            Self::Small { lo, hi, exp } => Some((join_i128(lo, hi), exp)),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_i64(v: i64) -> Self {
        Self::small(v as i128, 0)
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self::small(v as i128, 0)
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Small { lo, hi, .. } => (*lo | *hi) == 0,
            Self::Big(b) => b.is_zero(),
            Self::PosInf => false,
        }
    }

    #[inline]
    pub fn is_positive(&self) -> bool {
        match self {
            Self::Small { lo, hi, .. } => join_i128(*lo, *hi) > 0,
            Self::Big(b) => !b.is_zero() && !b.neg,
            Self::PosInf => true,
        }
    }

    #[inline]
    pub fn is_negative(&self) -> bool {
        match self {
            Self::Small { lo, hi, .. } => join_i128(*lo, *hi) < 0,
            Self::Big(b) => !b.is_zero() && b.neg,
            Self::PosInf => false,
        }
    }

    pub fn neg(&self) -> Self {
        match self {
            Self::Small { lo, hi, exp } => {
                let coeff = join_i128(*lo, *hi);
                if coeff == i128::MIN {
                    let mut big = self.to_big();
                    big.neg = false;
                    big.into_dec()
                } else {
                    Self::small(-coeff, *exp)
                }
            }
            Self::Big(b) => {
                let mut cloned = (**b).clone();
                if !cloned.is_zero() {
                    cloned.neg = !cloned.neg;
                }
                Self::Big(Box::new(cloned))
            }
            Self::PosInf => Self::PosInf,
        }
    }

    /// Truncate towards zero to `i64` (matches Python `int(Decimal)` for non-negative TPU counts).
    pub fn to_i64_trunc(&self) -> i64 {
        match self {
            Self::Small { lo, hi, exp } => {
                let coeff = join_i128(*lo, *hi);
                if coeff == 0 || *exp == 0 {
                    return coeff as i64;
                }
                if *exp > 0 {
                    let e = (*exp as usize).min(38);
                    return coeff.saturating_mul(POW10_U128[e] as i128) as i64;
                }
                let neg_e = (-*exp) as usize;
                if neg_e >= 39 {
                    0
                } else {
                    (coeff / (POW10_U128[neg_e] as i128)) as i64
                }
            }
            Self::Big(b) => {
                if b.is_zero() {
                    return 0;
                }
                let digits = limbs_to_digit_string(&b.limbs);
                let int_len = digits.len() as i64 + b.exp;
                if int_len <= 0 {
                    return 0;
                }
                let mut s = if int_len as usize >= digits.len() {
                    let mut out = digits;
                    out.extend(std::iter::repeat_n('0', int_len as usize - out.len()));
                    out
                } else {
                    digits[..int_len as usize].to_string()
                };
                if b.neg {
                    s.insert(0, '-');
                }
                s.parse::<i64>().unwrap_or(0)
            }
            Self::PosInf => i64::MAX,
        }
    }

    /// Parse a Python `Decimal` string representation (e.g. `"0"`, `"1.25"`, `"1E-7"`, `"Infinity"`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Err("empty decimal string".to_string());
        }
        let mut idx = 0;
        let neg = match bytes[0] {
            b'-' => {
                idx = 1;
                true
            }
            b'+' => {
                idx = 1;
                false
            }
            _ => false,
        };
        let rest = &s[idx..];
        if rest.eq_ignore_ascii_case("infinity") || rest.eq_ignore_ascii_case("inf") {
            return if neg {
                Err("negative infinity is not supported".to_string())
            } else {
                Ok(Self::PosInf)
            };
        }

        // Single-pass scan over mantissa digits + optional `.` + optional `e`/`E` exponent.
        let rbytes = rest.as_bytes();
        let mut pos = 0usize;
        let mut seen_dot = false;
        let mut digit_count = 0usize;
        let mut frac_len = 0i64;
        let mut mag = 0u128;
        let mut sig_count = 0usize;
        let mut overflow = false;

        while pos < rbytes.len() {
            let b = rbytes[pos];
            if b.is_ascii_digit() {
                digit_count += 1;
                if seen_dot {
                    frac_len += 1;
                }
                let d = (b - b'0') as u128;
                if !overflow && (sig_count > 0 || d != 0) {
                    sig_count += 1;
                    if sig_count > 38 {
                        overflow = true;
                    } else {
                        match mag.checked_mul(10).and_then(|v| v.checked_add(d)) {
                            Some(v) if v <= i128::MAX as u128 => mag = v,
                            _ => overflow = true,
                        }
                    }
                }
                pos += 1;
            } else if b == b'.' && !seen_dot {
                seen_dot = true;
                pos += 1;
            } else if b == b'e' || b == b'E' {
                break;
            } else {
                return Err(format!("invalid decimal digits in {raw:?}"));
            }
        }
        if digit_count == 0 {
            return Err(format!("invalid decimal mantissa in {raw:?}"));
        }
        let mantissa_bytes = &rbytes[..pos];
        let explicit_exp: i64 = if pos < rbytes.len() {
            rest[pos + 1..]
                .parse::<i64>()
                .map_err(|_| format!("invalid decimal exponent in {raw:?}"))?
        } else {
            0
        };
        let exp = explicit_exp
            .checked_sub(frac_len)
            .ok_or_else(|| format!("decimal exponent overflow in {raw:?}"))?;

        if !overflow {
            if let Ok(exp32) = i32::try_from(exp) {
                let coeff = if mag == 0 {
                    0
                } else if neg {
                    -(mag as i128)
                } else {
                    mag as i128
                };
                return Ok(Self::small(coeff, exp32));
            }
        }

        // Slow path: parse arbitrary-length digit string into base-10^9 limbs.
        let mut all_digits = Vec::with_capacity(mantissa_bytes.len());
        let mut started = false;
        for &b in mantissa_bytes {
            if b == b'.' || (!started && b == b'0') {
                continue;
            }
            started = true;
            all_digits.push(b);
        }
        let mut limbs = Vec::with_capacity(all_digits.len().div_ceil(BASE_DIGITS));
        let mut end = all_digits.len();
        while end > 0 {
            let start = end.saturating_sub(BASE_DIGITS);
            let mut val = 0u32;
            for &b in &all_digits[start..end] {
                val = val * 10 + (b - b'0') as u32;
            }
            limbs.push(val);
            end = start;
        }
        trim_limbs(&mut limbs);
        Ok(BigDec {
            neg: !limbs.is_empty() && neg,
            limbs,
            exp,
        }
        .into_dec())
    }

    fn to_big(&self) -> BigDec {
        match self {
            Self::Small { lo, hi, exp } => {
                let coeff = join_i128(*lo, *hi);
                BigDec::from_u128(coeff < 0, coeff.unsigned_abs(), *exp as i64)
            }
            Self::Big(b) => (**b).clone(),
            Self::PosInf => unreachable!("to_big called on PosInf"),
        }
    }

    /// Exact addition rounded to `prec` significant digits (`ROUND_HALF_EVEN`).
    pub fn add(&self, other: &Self, prec: usize) -> Self {
        if matches!(self, Self::PosInf) || matches!(other, Self::PosInf) {
            return Self::PosInf;
        }
        if let (Some((ca, ea)), Some((cb, eb))) = (self.as_small(), other.as_small()) {
            if ea == eb {
                if let Some(sum) = ca.checked_add(cb) {
                    if digits_u128(sum.unsigned_abs()) <= prec {
                        return Self::small(sum, ea);
                    }
                }
            } else if let Some(diff) = ea.checked_sub(eb) {
                let abs_diff = diff.unsigned_abs() as usize;
                if abs_diff <= 38 {
                    let scale = POW10_U128[abs_diff] as i128;
                    let aligned = if diff > 0 {
                        ca.checked_mul(scale).and_then(|a| a.checked_add(cb))
                    } else {
                        cb.checked_mul(scale).and_then(|b| ca.checked_add(b))
                    };
                    if let Some(sum) = aligned {
                        if digits_u128(sum.unsigned_abs()) <= prec {
                            return Self::small(sum, ea.min(eb));
                        }
                    }
                }
            }
        }
        add_big(self.to_big(), other.to_big(), prec).into_dec()
    }

    /// Exact subtraction rounded to `prec` significant digits (`ROUND_HALF_EVEN`).
    #[inline]
    pub fn sub(&self, other: &Self, prec: usize) -> Self {
        self.add(&other.neg(), prec)
    }

    /// Exact multiplication rounded to `prec` significant digits (`ROUND_HALF_EVEN`).
    pub fn mul(&self, other: &Self, prec: usize) -> Self {
        match (self, other) {
            (Self::PosInf, x) | (x, Self::PosInf) => {
                return if x.is_zero() {
                    Self::ZERO
                } else {
                    Self::PosInf
                };
            }
            _ => {}
        }
        if let (Some((ca, ea)), Some((cb, eb))) = (self.as_small(), other.as_small()) {
            if let (Some(prod), Some(exp)) = (ca.checked_mul(cb), ea.checked_add(eb)) {
                if digits_u128(prod.unsigned_abs()) <= prec {
                    return Self::small(prod, exp);
                }
            }
        }
        let ba = self.to_big();
        let bb = other.to_big();
        round_limbs_to_prec(
            ba.neg ^ bb.neg,
            mul_limbs(&ba.limbs, &bb.limbs),
            ba.exp + bb.exp,
            prec,
        )
        .into_dec()
    }

    /// Exact IBM General Decimal division rounded to `prec` significant digits (`ROUND_HALF_EVEN`).
    pub fn div(&self, other: &Self, prec: usize) -> Self {
        if matches!(self, Self::PosInf) {
            return Self::PosInf;
        }
        if matches!(other, Self::PosInf) {
            return Self::ZERO;
        }
        if other.is_zero() {
            return Self::PosInf;
        }
        if self.is_zero() {
            let exp_of = |d: &Self| match d {
                Self::Small { exp, .. } => *exp as i64,
                Self::Big(b) => b.exp,
                Self::PosInf => 0,
            };
            let exp = exp_of(self) - exp_of(other);
            return match i32::try_from(exp) {
                Ok(e32) => Self::small(0, e32),
                Err(_) => Self::Big(Box::new(BigDec {
                    neg: false,
                    limbs: Vec::new(),
                    exp,
                })),
            };
        }

        // Fast path for `Small / Small` when `prec <= 28`.
        if let (Some((ca, ea)), Some((cb, eb))) = (self.as_small(), other.as_small()) {
            let neg = (ca < 0) ^ (cb < 0);
            let ua = ca.unsigned_abs();
            let ub = cb.unsigned_abs();
            if ub == 1 && eb == 0 && digits_u128(ua) <= prec {
                return Self::small(if neg { -(ua as i128) } else { ua as i128 }, ea);
            }
            if prec <= 28 {
                let (da, db) = (digits_u128(ua), digits_u128(ub));
                if let Some(cmp_aligned) = cmp_aligned_u128(ua, da, ub, db) {
                    let adjust = if cmp_aligned != Ordering::Less { -1 } else { 0 };
                    let shift = db as isize - da as isize + prec as isize + adjust;
                    if shift >= 0 && da + (shift as usize) <= 38 && ub <= (u128::MAX / 2) {
                        if let Some(scaled) = ua.checked_mul(POW10_U128[shift as usize]) {
                            let mut q = scaled / ub;
                            let r = scaled % ub;
                            let ideal_exp = ea as i64 - eb as i64;
                            let mut q_exp = ideal_exp - shift as i64;
                            if r == 0 {
                                while q_exp < ideal_exp && q % 10 == 0 {
                                    q /= 10;
                                    q_exp += 1;
                                }
                            } else {
                                let round_up = match (r * 2).cmp(&ub) {
                                    Ordering::Greater => true,
                                    Ordering::Equal => q & 1 == 1,
                                    Ordering::Less => false,
                                };
                                if round_up {
                                    q += 1;
                                    if q >= POW10_U128[prec] {
                                        q /= 10;
                                        q_exp += 1;
                                    }
                                }
                            }
                            if q <= i128::MAX as u128 {
                                if let Ok(e32) = i32::try_from(q_exp) {
                                    return Self::small(
                                        if neg { -(q as i128) } else { q as i128 },
                                        e32,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        div_big(self.to_big(), other.to_big(), prec).into_dec()
    }

    /// Format matching Python's `str(Decimal)`.
    pub fn to_sci_string(&self) -> String {
        match self {
            Self::PosInf => "Infinity".to_string(),
            Self::Small { lo, hi, exp } => {
                let coeff = join_i128(*lo, *hi);
                if coeff == 0 {
                    format_sci(false, "0", *exp as i64)
                } else {
                    format_sci(coeff < 0, &coeff.unsigned_abs().to_string(), *exp as i64)
                }
            }
            Self::Big(b) => {
                if b.is_zero() {
                    format_sci(false, "0", b.exp)
                } else {
                    format_sci(b.neg, &limbs_to_digit_string(&b.limbs), b.exp)
                }
            }
        }
    }
}

fn cmp_aligned_u128(ua: u128, da: usize, ub: u128, db: usize) -> Option<Ordering> {
    match da.cmp(&db) {
        Ordering::Equal => Some(ua.cmp(&ub)),
        Ordering::Less => Some(ua.checked_mul(*POW10_U128.get(db - da)?)?.cmp(&ub)),
        Ordering::Greater => Some(ua.cmp(&ub.checked_mul(*POW10_U128.get(da - db)?)?)),
    }
}

fn cmp_aligned_limbs(a: &[u32], da: usize, b: &[u32], db: usize) -> Ordering {
    match da.cmp(&db) {
        Ordering::Equal => cmp_limbs(a, b),
        Ordering::Less => cmp_limbs(&mul_pow10_limbs(a, db - da), b),
        Ordering::Greater => cmp_limbs(a, &mul_pow10_limbs(b, da - db)),
    }
}

fn add_big(a: BigDec, b: BigDec, prec: usize) -> BigDec {
    if a.is_zero() && b.is_zero() {
        return BigDec {
            neg: false,
            limbs: Vec::new(),
            exp: a.exp.min(b.exp),
        };
    }

    let (hi, lo) = if a.is_zero() {
        (b, a)
    } else if b.is_zero() || a.adjusted_exp() >= b.adjusted_exp() {
        (a, b)
    } else {
        (b, a)
    };

    let hi_adj = hi.adjusted_exp();
    if lo.is_zero() {
        let min_exp_for_zero = hi_adj - (prec as i64) + 1;
        let target_exp = hi.exp.min(lo.exp).max(min_exp_for_zero.min(hi.exp));
        let shifted = if hi.exp > target_exp {
            mul_pow10_limbs(&hi.limbs, (hi.exp - target_exp) as usize)
        } else {
            hi.limbs
        };
        return round_limbs_to_prec(hi.neg, shifted, target_exp, prec);
    }

    // Bound exponent gap to O(prec) with a sticky digit for adversarial exponents.
    let sticky_cutoff = hi_adj - (prec as i64) - 2;
    let lo_eff = if lo.adjusted_exp() < sticky_cutoff {
        BigDec {
            neg: lo.neg,
            limbs: vec![1],
            exp: sticky_cutoff - 1,
        }
    } else {
        lo
    };

    let target_exp = hi.exp.min(lo_eff.exp);
    let hi_aligned = mul_pow10_limbs(&hi.limbs, (hi.exp - target_exp) as usize);
    let lo_aligned = mul_pow10_limbs(&lo_eff.limbs, (lo_eff.exp - target_exp) as usize);

    let (neg, sum) = if hi.neg == lo_eff.neg {
        (hi.neg, add_limbs(&hi_aligned, &lo_aligned))
    } else {
        match cmp_limbs(&hi_aligned, &lo_aligned) {
            Ordering::Greater => (hi.neg, sub_limbs(&hi_aligned, &lo_aligned)),
            Ordering::Less => (lo_eff.neg, sub_limbs(&lo_aligned, &hi_aligned)),
            Ordering::Equal => (false, Vec::new()),
        }
    };

    round_limbs_to_prec(neg, sum, target_exp, prec)
}

fn div_big(a: BigDec, b: BigDec, prec: usize) -> BigDec {
    let neg = a.neg ^ b.neg;
    let (da, db) = (a.num_digits(), b.num_digits());
    let adjust = if cmp_aligned_limbs(&a.limbs, da, &b.limbs, db) != Ordering::Less {
        -1
    } else {
        0
    };
    let shift = db as isize - da as isize + prec as isize + adjust;
    let ideal_exp = a.exp - b.exp;

    let (num, den) = if shift >= 0 {
        (mul_pow10_limbs(&a.limbs, shift as usize), b.limbs)
    } else {
        (a.limbs, mul_pow10_limbs(&b.limbs, (-shift) as usize))
    };

    let (mut q, r) = div_rem_limbs(&num, &den);
    let mut q_exp = ideal_exp - shift as i64;

    if r.is_empty() {
        while q_exp < ideal_exp && !q.is_empty() && q[0] % 10 == 0 {
            (q, _) = div_rem_limbs_u32(&q, 10);
            q_exp += 1;
        }
    } else {
        let round_up = match cmp_limbs(&mul_limbs_u32(&r, 2), &den) {
            Ordering::Greater => true,
            Ordering::Equal => limbs_is_odd(&q),
            Ordering::Less => false,
        };
        if round_up {
            add_one_limbs(&mut q);
            if limbs_num_digits(&q) > prec {
                (q, _) = div_rem_limbs_u32(&q, 10);
                q_exp += 1;
            }
        }
    }

    BigDec {
        neg: !q.is_empty() && neg,
        limbs: q,
        exp: q_exp,
    }
}

fn cmp_big(a: &BigDec, b: &BigDec) -> Ordering {
    let sign = |d: &BigDec| -> i8 {
        if d.is_zero() {
            0
        } else if d.neg {
            -1
        } else {
            1
        }
    };
    let (sa, sb) = (sign(a), sign(b));
    if sa != sb {
        return sa.cmp(&sb);
    }
    if sa == 0 {
        return Ordering::Equal;
    }
    let ord_mag = a
        .adjusted_exp()
        .cmp(&b.adjusted_exp())
        .then_with(|| cmp_aligned_limbs(&a.limbs, a.num_digits(), &b.limbs, b.num_digits()));
    if sa < 0 {
        ord_mag.reverse()
    } else {
        ord_mag
    }
}

impl Ord for Dec {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::PosInf, Self::PosInf) => Ordering::Equal,
            (Self::PosInf, _) => Ordering::Greater,
            (_, Self::PosInf) => Ordering::Less,
            _ => {
                if let (Some((ca, ea)), Some((cb, eb))) = (self.as_small(), other.as_small()) {
                    if ca == 0 && cb == 0 {
                        return Ordering::Equal;
                    }
                    let (sa, sb) = (ca.signum(), cb.signum());
                    if sa != sb {
                        return sa.cmp(&sb);
                    }
                    if ea == eb {
                        return ca.cmp(&cb);
                    }
                    let (ua, ub) = (ca.unsigned_abs(), cb.unsigned_abs());
                    let (da, db) = (digits_u128(ua), digits_u128(ub));
                    let adj_a = ea as i64 + da as i64 - 1;
                    let adj_b = eb as i64 + db as i64 - 1;
                    let ord_mag = adj_a.cmp(&adj_b).then_with(|| {
                        cmp_aligned_u128(ua, da, ub, db).unwrap_or_else(|| {
                            let (ba, bb) = (self.to_big(), other.to_big());
                            cmp_aligned_limbs(&ba.limbs, da, &bb.limbs, db)
                        })
                    });
                    return if sa < 0 { ord_mag.reverse() } else { ord_mag };
                }
                cmp_big(&self.to_big(), &other.to_big())
            }
        }
    }
}

impl PartialOrd for Dec {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Dec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Dec {}

impl fmt::Display for Dec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_sci_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_dec_layout() {
        assert_eq!(std::mem::size_of::<Dec>(), 24);
        assert_eq!(std::mem::align_of::<Dec>(), 8);
    }

    #[test]
    fn division_matches_python_decimal_28() {
        let cases = [
            ("1000", "3600", "0.2777777777777777777777777778"),
            ("7000", "3600", "1.944444444444444444444444444"),
            ("1800", "3600", "0.5"),
            ("3600", "3600", "1"),
            ("0", "3600", "0"),
            ("1", "3", "0.3333333333333333333333333333"),
            ("2", "3", "0.6666666666666666666666666667"),
            ("5", "2", "2.5"),
            ("1", "8", "0.125"),
            ("1", "10000000", "1E-7"),
            ("1.00", "2", "0.50"),
            ("2.00", "1", "2.00"),
            (
                "10000000000000000000000000000",
                "1",
                "1.000000000000000000000000000E+28",
            ),
        ];
        for (a, b, expected) in cases {
            let da = Dec::parse(a).unwrap();
            let db = Dec::parse(b).unwrap();
            assert_eq!(da.div(&db, 28).to_sci_string(), expected, "{a} / {b}");
        }
    }

    #[test]
    fn addition_and_subtraction_edge_cases() {
        assert_eq!(
            Dec::parse("0.3")
                .unwrap()
                .sub(&Dec::parse("0.1").unwrap(), 28),
            Dec::parse("0.2").unwrap()
        );
        assert_eq!(
            Dec::parse("1E+30")
                .unwrap()
                .add(&Dec::parse("0").unwrap(), 28)
                .to_sci_string(),
            "1.000000000000000000000000000E+30"
        );
        assert_eq!(
            Dec::parse("1E+30")
                .unwrap()
                .add(&Dec::parse("1E-30").unwrap(), 28)
                .to_sci_string(),
            "1.000000000000000000000000000E+30"
        );
        let big = Dec::parse("1E+300").unwrap();
        let tiny = Dec::parse("1E-300").unwrap();
        let sum = big.add(&tiny, 2048);
        assert!(sum > big);
        assert_eq!(sum.sub(&big, 2048), tiny);
    }

    #[test]
    fn formatting_and_comparison_parity() {
        for s in [
            "0", "0.0", "0.00", "1.00", "1E+2", "1E-6", "1E-7", "1.23E-7", "0E-5", "0E-7",
        ] {
            let d = Dec::parse(s).unwrap();
            let expected = match s {
                "1E-6" => "0.000001",
                "0E-5" => "0.00000",
                other => other,
            };
            assert_eq!(d.to_sci_string(), expected, "for {s}");
        }
        assert_eq!(Dec::parse("1.00").unwrap(), Dec::parse("1").unwrap());
        assert_eq!(Dec::parse("0.00").unwrap(), Dec::ZERO);
        assert!(Dec::PosInf > Dec::parse("1E+999").unwrap());
        assert_eq!(Dec::PosInf, Dec::PosInf);
    }
}
