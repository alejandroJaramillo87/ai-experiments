/*
 * fmath — the transcendental functions the engine computes with.
 *
 * `f32::tanh`, `exp`, `powf` and `sin_cos` in std forward to the system C
 * library, and its rounding of these functions is not fixed: glibc changed
 * several of them between releases, so the same binary source produced
 * logits two units in the last place apart on two Ubuntu versions and a
 * bit-exact fixture recorded on one failed on the other. These wrappers call
 * the pure-Rust `libm` crate instead, so a logit, a sampled token and a
 * probe score are the same bits on every machine that builds this lockfile.
 *
 * Everything that feeds one of those three goes through here. The f64
 * measurement code (perplexity, KL) compares with tolerances and stays on
 * std.
 */

pub fn tanh(x: f32) -> f32 {
    libm::tanhf(x)
}

pub fn exp(x: f32) -> f32 {
    libm::expf(x)
}

pub fn powf(base: f32, exponent: f32) -> f32 {
    libm::powf(base, exponent)
}

pub fn sin_cos(x: f32) -> (f32, f32) {
    (libm::sinf(x), libm::cosf(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wrappers_agree_with_std_to_within_rounding() {
        // Not a bit comparison: std's results are the platform's, which is
        // the reason this module exists. This pins that each wrapper is the
        // function its name says, so a swapped call cannot pass.
        for x in [-3.5f32, -1.0, -0.25, 0.0, 0.25, 1.0, 3.5] {
            assert!((tanh(x) - x.tanh()).abs() < 1e-6, "tanh({x})");
            assert!((exp(x) - x.exp()).abs() <= x.exp() * 1e-6, "exp({x})");
            let (s, c) = sin_cos(x);
            assert!((s - x.sin()).abs() < 1e-6, "sin({x})");
            assert!((c - x.cos()).abs() < 1e-6, "cos({x})");
        }
        assert!((powf(10_000.0, -0.5) - 0.01).abs() < 1e-8);
    }

    #[test]
    fn exact_cases_are_exact() {
        // The RoPE table relies on pair 0 rotating at the position itself.
        assert_eq!(powf(10_000.0, 0.0), 1.0);
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(tanh(0.0), 0.0);
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
    }
}
