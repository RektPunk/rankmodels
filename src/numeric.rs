use crate::linalg::inverse_diag;

/// Numerically stable logistic function.
pub(crate) fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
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
    use super::{logistic, logsumexp, standard_errors};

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
