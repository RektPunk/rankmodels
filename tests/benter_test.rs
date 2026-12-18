use std::collections::HashSet;

use rankmodels::benter::model::{fit, log_prob, pairwise_probability};
use rankmodels::benter::sampling::sample;
use rankmodels::plackett_luce::model::log_prob as plackett_luce_log_prob;

fn rows(values: &[&[&str]]) -> Vec<Vec<String>> {
    values
        .iter()
        .map(|row| row.iter().map(|item| (*item).to_string()).collect())
        .collect()
}

fn rankings() -> Vec<Vec<String>> {
    rows(&[
        &["a", "b", "c"],
        &["a", "b", "c"],
        &["a", "b", "c"],
        &["a", "c", "b"],
        &["a", "c", "b"],
        &["b", "a", "c"],
        &["b", "c", "a"],
        &["c", "a", "b"],
    ])
}

fn permutations(values: &mut [String], next: usize, output: &mut Vec<Vec<String>>) {
    if next == values.len() {
        output.push(values.to_vec());
        return;
    }
    for index in next..values.len() {
        values.swap(next, index);
        permutations(values, next + 1, output);
        values.swap(next, index);
    }
}

#[test]
fn fit_recovers_ability_order() {
    let data = rankings();
    let fitted = fit(&data, &vec![1.0; data.len()], 1e-10, 100).unwrap();

    assert_eq!(fitted.items, vec!["a", "b", "c"]);
    assert_eq!(fitted.coef_names, vec!["a", "b"]);
    assert!(fitted.coefficients[0] > fitted.coefficients[1]);
    assert!(fitted.coefficients[1] > 0.0);
    assert!(
        fitted
            .std_errors
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
    );
    assert_eq!(fitted.damping[0], 1.0);
    assert!(fitted.damping[1] <= 1.0);
    assert!(fitted.log_likelihood.is_finite());
    assert!(fitted.converged);
}

#[test]
fn log_prob_matches_manual_benter_formula() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let coefficients = vec![1.0, -0.5];
    let damping = vec![1.0, 0.5];
    let data = rows(&[&["b", "a", "c"]]);

    let stage_one = (-0.5_f64).exp() / (1.0_f64.exp() + (-0.5_f64).exp() + 1.0);
    let stage_two = 0.5_f64.exp() / (0.5_f64.exp() + 1.0);
    let expected = stage_one.ln() + stage_two.ln();

    let actual = log_prob(&data, &coefficients, &items, &damping).unwrap();
    assert!((actual[0] - expected).abs() < 1e-12);
}

#[test]
fn all_ones_damping_matches_plackett_luce() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let coefficients = vec![1.0, -0.5];
    let damping = vec![1.0, 1.0];
    let data = rankings();

    let benter = log_prob(&data, &coefficients, &items, &damping).unwrap();
    let plackett_luce = plackett_luce_log_prob(&data, &coefficients, &items).unwrap();
    for (left, right) in benter.iter().zip(plackett_luce) {
        assert!((left - right).abs() < 1e-12);
    }
}

#[test]
fn log_prob_sums_to_log_likelihood() {
    let data = rankings();
    let fitted = fit(&data, &vec![1.0; data.len()], 1e-10, 100).unwrap();
    let total: f64 = log_prob(&data, &fitted.coefficients, &fitted.items, &fitted.damping)
        .unwrap()
        .iter()
        .sum();

    assert!((total - fitted.log_likelihood).abs() < 1e-8);
}

#[test]
fn normalizer_sums_to_one() {
    let items = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "d".to_string(),
    ];
    let coefficients = vec![0.8, -0.3, 0.1];
    let damping = vec![1.0, 0.7, 0.4];
    let mut all = Vec::new();
    permutations(&mut items.clone(), 0, &mut all);

    let total: f64 = log_prob(&all, &coefficients, &items, &damping)
        .unwrap()
        .iter()
        .map(|value| value.exp())
        .sum();

    assert!((total - 1.0).abs() < 1e-12);
}

#[test]
fn partial_rankings_are_supported() {
    let data = rows(&[&["a"], &["a"], &["a"], &["b"], &["a", "c"], &["a", "c"]]);
    let fitted = fit(&data, &vec![1.0; data.len()], 1e-10, 100).unwrap();

    assert_eq!(fitted.items, vec!["a", "b", "c"]);
    assert!(fitted.damping.iter().all(|value| *value <= 1.0));
    let terms = log_prob(&data, &fitted.coefficients, &fitted.items, &fitted.damping).unwrap();
    assert!(terms.iter().all(|value| value.is_finite()));
    assert!((terms.iter().sum::<f64>() - fitted.log_likelihood).abs() < 1e-8);

    for ranking in sample(&fitted.coefficients, &fitted.items, &fitted.damping, 5, 42).unwrap() {
        assert_eq!(ranking.len(), 3);
        assert_eq!(ranking.iter().collect::<HashSet<_>>().len(), 3);
    }
}

#[test]
fn predict_pairwise_probability() {
    let data = rankings();
    let fitted = fit(&data, &vec![1.0; data.len()], 1e-10, 100).unwrap();

    let probabilities = pairwise_probability(&fitted.coefficients, &[0, 2], &[1, 0]).unwrap();
    assert!(probabilities[0] > 0.5);
    assert!(probabilities[1] < 0.5);

    let reverse = pairwise_probability(&fitted.coefficients, &[1], &[0]).unwrap();
    assert!((probabilities[0] + reverse[0] - 1.0).abs() < 1e-12);
}

#[test]
fn sampling_is_reproducible_and_complete() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let coefficients = vec![1.0, -0.5];
    let damping = vec![1.0, 0.5];

    let first = sample(&coefficients, &items, &damping, 20, 42).unwrap();
    let second = sample(&coefficients, &items, &damping, 20, 42).unwrap();

    assert_eq!(first, second);
    assert_eq!(first.len(), 20);
    for ranking in first {
        assert_eq!(ranking.iter().collect::<HashSet<_>>().len(), 3);
    }
}

#[test]
fn sampling_distribution_matches_log_prob() {
    let items = vec!["c".to_string(), "a".to_string(), "b".to_string()];
    let coefficients = vec![0.7, -0.2];
    let damping = vec![1.0, 0.5];
    let mut all = Vec::new();
    permutations(&mut items.clone(), 0, &mut all);

    let draws = sample(&coefficients, &items, &damping, 60_000, 11).unwrap();
    let mut counts = vec![0_u64; all.len()];
    for draw in draws {
        let index = all.iter().position(|ranking| ranking == &draw).unwrap();
        counts[index] += 1;
    }
    let probabilities = log_prob(&all, &coefficients, &items, &damping).unwrap();
    for (count, log_probability) in counts.iter().zip(probabilities) {
        let expected = log_probability.exp();
        let observed = *count as f64 / 60_000.0;
        assert!(
            (observed - expected).abs() < 0.01,
            "expected={expected}, observed={observed}"
        );
    }
}

#[test]
fn sampling_favours_stronger_item() {
    let items = vec!["a".to_string(), "b".to_string()];
    let coefficients = vec![2.0];
    let damping = vec![1.0];

    let draws = sample(&coefficients, &items, &damping, 300, 7).unwrap();
    let first_count = draws.iter().filter(|ranking| ranking[0] == "a").count();
    assert!(first_count > 250);
}

#[test]
fn fit_recovers_damping_from_sampled_data() {
    let items = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "d".to_string(),
    ];
    let coefficients = vec![1.2, 0.4, -0.5];
    let damping = vec![1.0, 0.5, 0.3];
    let data = sample(&coefficients, &items, &damping, 6000, 27).unwrap();
    let fitted = fit(&data, &vec![1.0; data.len()], 1e-10, 100).unwrap();

    assert_eq!(fitted.damping[0], 1.0);
    assert!((fitted.damping[1] - 0.5).abs() < 0.15);
    assert!((fitted.damping[2] - 0.3).abs() < 0.15);
}

#[test]
fn validation_errors() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let coefficients = vec![1.0, -0.5];
    let damping = vec![1.0, 0.5];

    assert!(fit(&[], &[], 1e-10, 100).is_err());
    assert!(fit(&[vec![]], &[1.0], 1e-10, 100).is_err());
    assert!(
        {
            let r = rows(&[&["a", "a"]]);
            fit(&r, &vec![1.0; r.len()], 1e-10, 100)
        }
        .is_err()
    );
    assert!(fit(&rankings(), &vec![1.0; rankings().len()], 0.0, 100).is_err());
    assert!(fit(&rankings(), &vec![1.0; rankings().len()], 1e-10, 0).is_err());

    assert!(log_prob(&rows(&[&["a", "z"]]), &coefficients, &items, &damping).is_err());
    assert!(log_prob(&rankings(), &[1.0], &items, &damping).is_err());
    assert!(log_prob(&rankings(), &coefficients, &items, &[1.0]).is_err());
    assert!(log_prob(&rankings(), &coefficients, &items, &[1.0, 1.1]).is_err());
    assert!(log_prob(&rankings(), &coefficients, &items, &[0.5, 0.5]).is_err());
    assert!(log_prob(&rankings(), &[f64::NAN, -0.5], &items, &damping).is_err());
    assert!(log_prob(&rankings(), &coefficients, &items, &[1.0, f64::NAN]).is_err());
}
