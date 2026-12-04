use std::collections::BTreeSet;

use rankmodels::rao_kupper::model::{FitOptions, RaoKupperDesign, fit, log_prob, predict};

fn make_design(
    rows: &[(&str, &str)],
    outcome: &[i32],
    weights: &[f64],
) -> (RaoKupperDesign, Vec<usize>, Vec<usize>) {
    let players: Vec<String> = rows
        .iter()
        .flat_map(|(first, second)| [(*first).to_string(), (*second).to_string()])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let baseline = players.len() - 1;
    let column = |player: &str| {
        players
            .iter()
            .position(|value| value == player)
            .unwrap_or(baseline)
            .min(baseline)
    };
    let left: Vec<usize> = rows.iter().map(|(first, _)| column(first)).collect();
    let right: Vec<usize> = rows.iter().map(|(_, second)| column(second)).collect();
    let design = RaoKupperDesign {
        left: left.clone(),
        right: right.clone(),
        outcome: outcome.to_vec(),
        weights: weights.to_vec(),
        levels: players,
    };
    (design, left, right)
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn probabilities(first: f64, second: f64, tie_parameter: f64) -> (f64, f64, f64) {
    let delta = tie_parameter.ln();
    let lower = sigmoid(first - second - delta);
    let upper = sigmoid(first - second + delta);
    (lower, upper - lower, 1.0 - upper)
}

#[test]
fn fit_recovers_abilities_and_tie_parameter() {
    let abilities = [1.0, 0.3, 0.0];
    let tie_parameter = 2.0;
    let pairs: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    let mut rows = Vec::new();
    let mut outcome = Vec::new();
    let mut weights = Vec::new();
    for (first, second) in pairs {
        let (first_probability, tie_probability, second_probability) =
            probabilities(abilities[first], abilities[second], tie_parameter);
        for (category, probability) in [
            (1, first_probability),
            (0, tie_probability),
            (-1, second_probability),
        ] {
            rows.push((first, second));
            outcome.push(category);
            weights.push((10_000.0 * probability).round());
        }
    }
    let names = ["a", "b", "c"];
    let named_rows: Vec<(&str, &str)> = rows
        .iter()
        .map(|&(first, second)| (names[first], names[second]))
        .collect();
    let (design, _, _) = make_design(&named_rows, &outcome, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();

    assert!(model.converged);
    assert!((model.coefficients[0] - abilities[0]).abs() < 1e-3);
    assert!((model.coefficients[1] - abilities[1]).abs() < 1e-3);
    assert!((model.tie_parameter - tie_parameter).abs() < 1e-3);
    assert!(model.tie_parameter_se > 0.0 && model.tie_parameter_se.is_finite());
    assert_eq!(model.coef_names, vec!["player:a", "player:b"]);
    assert_eq!(model.levels, vec!["a", "b", "c"]);
    assert!(model.log_likelihood.is_finite());
}

#[test]
fn predict_probabilities_are_ordered_and_sum_to_one() {
    let rows: Vec<(&str, &str)> = ["a", "b", "c"]
        .iter()
        .flat_map(|_| [("a", "b"), ("a", "c"), ("b", "c")])
        .collect();
    let outcome = vec![1; rows.len()];
    let weights = vec![1.0; rows.len()];
    let (design, left, right) = make_design(&rows, &outcome, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();

    let (first, tie, second) =
        predict(&model.coefficients, model.tie_parameter, &left, &right).unwrap();
    for ((&first, &tie), &second) in first.iter().zip(&tie).zip(&second) {
        assert!(first > 0.0 && tie > 0.0 && second > 0.0);
        assert!((first + tie + second - 1.0).abs() < 1e-12);
    }

    let probability = predict(&model.coefficients, model.tie_parameter, &[0], &[2]).unwrap();
    assert_eq!(probability.0.len(), 1);
    assert!(probability.0[0] > probability.2[0]);

    let reversed = predict(&model.coefficients, model.tie_parameter, &[2], &[0]).unwrap();
    assert!((reversed.0[0] - probability.2[0]).abs() < 1e-12);
    assert!((reversed.2[0] - probability.0[0]).abs() < 1e-12);
    assert!((reversed.1[0] - probability.1[0]).abs() < 1e-12);
}

#[test]
fn predict_matches_rao_kupper_probabilities() {
    let (first, tie, second) = predict(&[0.0], 2.0, &[0], &[1]).unwrap();
    assert!((first[0] - 1.0 / 3.0).abs() < 1e-12);
    assert!((tie[0] - 1.0 / 3.0).abs() < 1e-12);
    assert!((second[0] - 1.0 / 3.0).abs() < 1e-12);

    let (_, more_ties, _) = predict(&[0.0], 3.0, &[0], &[1]).unwrap();
    assert!((more_ties[0] - 0.5).abs() < 1e-12);
    assert!(more_ties[0] > tie[0]);

    let (strong, _, weak) = predict(&[1.0], 1.5, &[0], &[1]).unwrap();
    assert!(strong[0] > weak[0]);
}

#[test]
fn log_prob_matches_predicted_categories() {
    let rows = vec![("a", "b"), ("a", "b"), ("a", "c"), ("b", "c")];
    let outcome = vec![1, 0, -1, 1];
    let weights = vec![1.0, 2.0, 3.0, 4.0];
    let (design, left, right) = make_design(&rows, &outcome, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();

    let (first, tie, second) =
        predict(&model.coefficients, model.tie_parameter, &left, &right).unwrap();
    let terms = log_prob(
        &model.coefficients,
        model.tie_parameter,
        &left,
        &right,
        &outcome,
        &weights,
    )
    .unwrap();
    assert!((terms.iter().sum::<f64>() - model.log_likelihood).abs() < 1e-8);
    for (index, (((&outcome, &first), &tie), (&second, &weight))) in outcome
        .iter()
        .zip(&first)
        .zip(&tie)
        .zip(second.iter().zip(&weights))
        .enumerate()
    {
        let probability = match outcome {
            1 => first,
            0 => tie,
            _ => second,
        };
        assert!((terms[index] - weight * probability.ln()).abs() < 1e-10);
    }
}

#[test]
fn no_ties_reduces_to_bradley_terry() {
    let mut rows = Vec::new();
    let mut outcome = Vec::new();
    let mut weights = Vec::new();
    for _ in 0..30 {
        rows.push(("a", "b"));
        outcome.push(1);
        weights.push(1.0);
    }
    for _ in 0..10 {
        rows.push(("a", "b"));
        outcome.push(-1);
        weights.push(1.0);
    }
    for _ in 0..20 {
        rows.push(("b", "c"));
        outcome.push(1);
        weights.push(1.0);
    }
    for _ in 0..15 {
        rows.push(("b", "c"));
        outcome.push(-1);
        weights.push(1.0);
    }
    let (design, _, _) = make_design(&rows, &outcome, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();

    assert!(model.converged);
    assert!(model.tie_parameter < 1.0 + 1e-6);
    assert!((model.coefficients[0] - 4.0_f64.ln()).abs() < 1e-6);
    assert!((model.coefficients[1] - (20.0_f64 / 15.0).ln()).abs() < 1e-6);
}

#[test]
fn standard_errors_are_finite() {
    let rows = vec![("a", "b"), ("a", "b"), ("b", "c"), ("b", "c")];
    let outcome = vec![1, 0, -1, 1];
    let weights = vec![1.0; 4];
    let (design, _, _) = make_design(&rows, &outcome, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();

    assert_eq!(model.std_errors.len(), model.coef_names.len());
    for &std_error in &model.std_errors {
        assert!(std_error.is_finite());
        assert!(std_error > 0.0);
    }
    assert!(model.tie_parameter_se.is_finite());
    assert!(model.tie_parameter_se > 0.0);
}

#[test]
fn rejects_invalid_inputs() {
    let empty = RaoKupperDesign {
        left: Vec::new(),
        right: Vec::new(),
        outcome: Vec::new(),
        weights: Vec::new(),
        levels: vec!["a".to_string(), "b".to_string()],
    };
    assert!(fit(&empty, &FitOptions::default()).is_err());

    let rows = vec![("a", "b")];
    let (mut design, _, _) = make_design(&rows, &[1], &[1.0]);
    design.outcome.push(1);
    assert!(fit(&design, &FitOptions::default()).is_err());

    let (mut design, _, _) = make_design(&rows, &[1], &[1.0]);
    design.outcome[0] = 2;
    assert!(fit(&design, &FitOptions::default()).is_err());

    let (mut design, _, _) = make_design(&rows, &[1], &[1.0]);
    design.weights[0] = -1.0;
    assert!(fit(&design, &FitOptions::default()).is_err());

    let (mut design, _, _) = make_design(&rows, &[1], &[1.0]);
    design.left[0] = 2;
    assert!(fit(&design, &FitOptions::default()).is_err());

    let duplicate = RaoKupperDesign {
        left: vec![0],
        right: vec![1],
        outcome: vec![1],
        weights: vec![1.0],
        levels: vec!["a".to_string(), "a".to_string()],
    };
    assert!(fit(&duplicate, &FitOptions::default()).is_err());

    let (design, left, right) = make_design(&rows, &[1], &[1.0]);
    let model = fit(&design, &FitOptions::default()).unwrap();
    assert!(predict(&model.coefficients, model.tie_parameter, &[0], &[0]).is_err());
    assert!(predict(&model.coefficients, 0.5, &left, &right).is_err());
    assert!(predict(&model.coefficients, f64::NAN, &left, &right).is_err());
    assert!(
        log_prob(
            &model.coefficients,
            model.tie_parameter,
            &left,
            &right,
            &[2],
            &[1.0]
        )
        .is_err()
    );
    assert!(
        log_prob(
            &model.coefficients,
            model.tie_parameter,
            &left,
            &right,
            &[1],
            &[-1.0]
        )
        .is_err()
    );
    assert!(predict(&[f64::NAN], model.tie_parameter, &left, &right).is_err());
    assert!(
        fit(
            &design,
            &FitOptions {
                tol: 0.0,
                max_iter: 1
            }
        )
        .is_err()
    );
    assert!(
        fit(
            &design,
            &FitOptions {
                tol: 1e-10,
                max_iter: 0
            }
        )
        .is_err()
    );
}
