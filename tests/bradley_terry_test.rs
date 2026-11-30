use std::collections::BTreeSet;

use rankmodels::bradley_terry::model::{BtDesign, FitOptions, fit, log_prob, predict};
use rankmodels::bradley_terry::sampling::sample;

fn make_design(
    rows: &[(&str, &str)],
    y: &[f64],
    weights: &[f64],
) -> (BtDesign, Vec<usize>, Vec<usize>) {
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
    let design = BtDesign {
        left: left.clone(),
        right: right.clone(),
        y: y.to_vec(),
        weights: weights.to_vec(),
        levels: players,
    };
    (design, left, right)
}

#[test]
fn fit_recovers_ability_order() {
    let rows: Vec<(&str, &str)> = [("a", "b"), ("b", "c"), ("a", "c")]
        .into_iter()
        .flat_map(|(first, second)| vec![(first, second); 20])
        .collect();
    let y: Vec<f64> = rows
        .iter()
        .enumerate()
        .map(|(index, _)| if index % 5 == 0 { 0.0 } else { 1.0 })
        .collect();
    let weights = vec![1.0; rows.len()];
    let (design, left, right) = make_design(&rows, &y, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();
    let terms = log_prob(&model.coefficients, &left, &right, &y, &weights).unwrap();

    assert!((terms.iter().sum::<f64>() - model.log_likelihood).abs() < 1e-8);
    assert!(model.coefficients[0] > model.coefficients[1]);
    assert!(model.coefficients[1] > 0.0);
    assert_eq!(model.coef_names, vec!["player:a", "player:b"]);
    assert_eq!(model.levels[2], "c");
    assert!(model.converged);
    assert!(model.log_likelihood.is_finite());
}

#[test]
fn predict_and_log_prob_match_logistic_terms() {
    let rows = vec![("a", "b"), ("b", "c"), ("a", "c")];
    let y = vec![1.0, 0.0, 1.0];
    let weights = vec![1.0, 2.0, 1.0];
    let (design, left, right) = make_design(&rows, &y, &weights);
    let model = fit(&design, &FitOptions::default()).unwrap();

    let probabilities = predict(&model.coefficients, &left, &right).unwrap();
    let terms = log_prob(&model.coefficients, &left, &right, &y, &weights).unwrap();
    assert_eq!(probabilities.len(), 3);
    assert_eq!(terms.len(), 3);
    for (((&probability, &term), &observed), &weight) in
        probabilities.iter().zip(&terms).zip(&y).zip(&weights)
    {
        let expected =
            weight * (observed * probability.ln() + (1.0 - observed) * (1.0 - probability).ln());
        assert!((term - expected).abs() < 1e-10);
    }
}

#[test]
fn standard_errors_are_finite() {
    let rows = vec![("a", "b"), ("a", "b"), ("b", "c"), ("b", "c")];
    let (design, _, _) = make_design(&rows, &vec![1.0; rows.len()], &vec![1.0; rows.len()]);
    let model = fit(&design, &FitOptions::default()).unwrap();

    assert_eq!(model.std_errors.len(), model.coef_names.len());
    for &std_error in &model.std_errors {
        assert!(std_error.is_finite());
        assert!(std_error > 0.0);
    }
}

#[test]
fn rejects_invalid_inputs() {
    let empty = BtDesign {
        left: Vec::new(),
        right: Vec::new(),
        y: Vec::new(),
        weights: Vec::new(),
        levels: vec!["a".to_string(), "b".to_string()],
    };
    assert!(fit(&empty, &FitOptions::default()).is_err());

    let rows = vec![("a", "b")];
    let (mut design, _, _) = make_design(&rows, &[1.0], &[1.0]);
    design.y.push(1.0);
    assert!(fit(&design, &FitOptions::default()).is_err());

    let (mut design, _, _) = make_design(&rows, &[1.0], &[1.0]);
    design.y[0] = 1.5;
    assert!(fit(&design, &FitOptions::default()).is_err());

    let (mut design, _, _) = make_design(&rows, &[1.0], &[1.0]);
    design.left[0] = 2;
    assert!(fit(&design, &FitOptions::default()).is_err());

    let duplicate = BtDesign {
        left: vec![0],
        right: vec![1],
        y: vec![1.0],
        weights: vec![1.0],
        levels: vec!["a".to_string(), "a".to_string()],
    };
    assert!(fit(&duplicate, &FitOptions::default()).is_err());

    let (design, left, right) = make_design(&rows, &[1.0], &[1.0]);
    let model = fit(&design, &FitOptions::default()).unwrap();
    assert!(predict(&model.coefficients, &[0], &[0]).is_err());
    assert!(log_prob(&model.coefficients, &left, &right, &[1.5], &[1.0]).is_err());
    assert!(log_prob(&model.coefficients, &left, &right, &[1.0], &[-1.0]).is_err());
    assert!(predict(&[f64::NAN], &left, &right).is_err());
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

#[test]
fn sampling_is_reproducible_and_complete() {
    let levels = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let abilities = vec![2.0, 0.5, 0.0];

    let first = sample(&abilities, &levels, 5, 42).unwrap();
    let second = sample(&abilities, &levels, 5, 42).unwrap();
    assert_eq!(first, second);

    for ranking in &first {
        assert_eq!(ranking.len(), levels.len());
        let unique: BTreeSet<_> = ranking.iter().collect();
        assert_eq!(unique.len(), levels.len());
    }
}

#[test]
fn sampling_rejects_invalid_arguments() {
    let levels = vec!["a".to_string(), "b".to_string()];

    assert!(sample(&[0.0], &levels, 1, 1).is_err());
    assert!(sample(&[0.0, f64::NAN], &levels, 1, 1).is_err());
    let duplicate = vec!["a".to_string(), "a".to_string()];
    assert!(sample(&[0.0, 0.0], &duplicate, 1, 1).is_err());
}
