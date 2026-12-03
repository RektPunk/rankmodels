use crate::linalg::inverse_diag;

const SQRT_2: f64 = std::f64::consts::SQRT_2;
const LN_2: f64 = std::f64::consts::LN_2;
/// `0.5 * ln(pi)`, the log gamma of `1 / 2`.
const LN_SQRT_PI: f64 = 0.572_364_942_924_700_1;
/// `0.5 * ln(2 * pi)`, the normalizing constant of the standard normal.
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
const TINY: f64 = 1e-300;

/// Numerically stable logistic function.
pub(crate) fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

/// `erf(x)` for `x >= 0` from the incomplete gamma series.
fn erf_series(x: f64) -> f64 {
    let x_squared = x * x;
    let mut ap = 0.5;
    let mut sum = 1.0 / ap;
    let mut delta = sum;
    for _ in 0..200 {
        ap += 1.0;
        delta *= x_squared / ap;
        sum += delta;
        if delta.abs() < sum.abs() * 1e-16 {
            break;
        }
    }
    sum * (0.5 * x_squared.ln() - x_squared - LN_SQRT_PI).exp()
}

/// Continued fraction for `Q(1 / 2, x^2) = erfc(x)` and its log.
fn erfc_continued_fraction(x: f64) -> (f64, f64) {
    let x_squared = x * x;
    let mut b = x_squared + 0.5;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for index in 1..200 {
        let a = -(index as f64) * (index as f64 - 0.5);
        b += 2.0;
        d = a * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + a / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    let log_scale = 0.5 * x_squared.ln() - x_squared - LN_SQRT_PI;
    (log_scale.exp() * h, log_scale + h.ln())
}

/// `erfc(x)` for `x >= 0`.
fn erfc_positive(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x >= 40.0 {
        return 0.0;
    }
    if x * x < 1.5 {
        1.0 - erf_series(x)
    } else {
        erfc_continued_fraction(x).0
    }
}

/// `ln(erfc(x))` for `x >= 0`, accurate in the far tail.
fn log_erfc_positive(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    if x >= 40.0 {
        return -x * x - x.ln() - LN_SQRT_PI;
    }
    if x * x < 1.5 {
        (1.0 - erf_series(x)).ln()
    } else {
        erfc_continued_fraction(x).1
    }
}

/// Standard normal cumulative distribution function.
pub(crate) fn normal_cdf(value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    if value >= 0.0 {
        1.0 - 0.5 * erfc_positive(value / SQRT_2)
    } else {
        0.5 * erfc_positive(-value / SQRT_2)
    }
}

/// Standard normal log cumulative distribution function.
pub(crate) fn normal_logcdf(value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    if value >= 0.0 {
        let tail = 0.5 * erfc_positive(value / SQRT_2);
        (-tail).ln_1p()
    } else {
        -LN_2 + log_erfc_positive(-value / SQRT_2)
    }
}

/// Standard normal log density.
pub(crate) fn normal_logpdf(value: f64) -> f64 {
    -0.5 * value * value - LN_SQRT_2PI
}

/// Log-sum-exp, including the correct limits for infinite input.
pub(crate) fn logsumexp(values: &[f64]) -> f64 {
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum.is_nan() || maximum == f64::INFINITY || maximum == f64::NEG_INFINITY {
        return maximum;
    }
    maximum
        + values
            .iter()
            .map(|value| (value - maximum).exp())
            .sum::<f64>()
            .ln()
}

/// Standard errors from the diagonal of a ridged information matrix's inverse.
/// A failed factorization yields NaN entries rather than an error.
pub(crate) fn standard_errors(information: &[Vec<f64>], ridge: f64) -> Vec<f64> {
    let n = information.len();
    inverse_diag(information, ridge)
        .unwrap_or_else(|_| vec![f64::NAN; n])
        .into_iter()
        .map(|variance| {
            if variance.is_finite() && variance > 0.0 {
                variance.sqrt()
            } else {
                f64::NAN
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{logistic, logsumexp, normal_cdf, normal_logcdf, normal_logpdf, standard_errors};

    #[test]
    fn logistic_is_symmetric_around_one_half() {
        assert_eq!(logistic(0.0), 0.5);
        for value in [0.1, 1.0, 10.0, 100.0] {
            assert!((logistic(value) + logistic(-value) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn logsumexp_handles_finite_and_infinite_input() {
        let expected = (1.0_f64.exp() + 2.0_f64.exp() + 3.0_f64.exp()).ln();
        assert!((logsumexp(&[1.0, 2.0, 3.0]) - expected).abs() < 1e-12);
        assert_eq!(logsumexp(&[f64::INFINITY, 1.0]), f64::INFINITY);
        assert_eq!(
            logsumexp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn normal_cdf_matches_known_values() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((normal_cdf(1.96) - 0.975_002_104_851_780_1).abs() < 1e-12);
        assert!((normal_cdf(-1.0) - 0.158_655_253_931_320_5).abs() < 1e-12);
        assert!((normal_cdf(-8.0) - 6.220_960_574_271_786e-16).abs() < 1e-25);
        for value in [-8.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 8.0] {
            assert!((normal_logcdf(value) - normal_cdf(value).ln()).abs() < 1e-10);
        }
        assert_eq!(normal_cdf(f64::NEG_INFINITY), 0.0);
        assert_eq!(normal_cdf(f64::INFINITY), 1.0);
        assert_eq!(normal_logcdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(normal_logcdf(f64::INFINITY), 0.0);
    }

    #[test]
    fn normal_logpdf_matches_density() {
        assert!(
            (normal_logpdf(0.0) - (1.0 / (2.0 * std::f64::consts::PI)).sqrt().ln()).abs() < 1e-12
        );
        for value in [-2.0_f64, -0.5, 0.0, 0.5, 2.0] {
            let expected = (-0.5 * value * value).exp() / (2.0 * std::f64::consts::PI).sqrt();
            assert!((normal_logpdf(value).exp() - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn standard_errors_use_the_inverse_diagonal() {
        let information = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let errors = standard_errors(&information, 0.0);
        assert!((errors[0] - (3.0_f64 / 11.0).sqrt()).abs() < 1e-12);
        assert!((errors[1] - (4.0_f64 / 11.0).sqrt()).abs() < 1e-12);
        assert!(
            standard_errors(&information, 1e6)
                .iter()
                .all(|value| value.is_finite())
        );
    }
}
