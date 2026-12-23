use rankmodels::plackett_luce::model::{fit, log_prob, pairwise_probability};
use rankmodels::plackett_luce::sampling::sample;

fn rankings() -> Vec<Vec<String>> {
    [
        vec!["a", "b", "c"],
        vec!["a", "b", "c"],
        vec!["a", "c", "b"],
        vec!["b", "a", "c"],
    ]
    .into_iter()
    .map(|ranking| ranking.into_iter().map(str::to_string).collect())
    .collect()
}

#[test]
fn fit_log_prob_and_pairwise_probability_are_consistent() {
    let rows = rankings();
    let model = fit(&rows, &vec![1.0; rows.len()], 1e-10, 100).unwrap();

    let terms = log_prob(&rows, &model.items, &model.coefficients).unwrap();
    let sum: f64 = terms.iter().sum();
    assert!((sum - model.log_likelihood).abs() < 1e-8);
    assert!(model.coefficients[0] > 0.0);
    assert_eq!(model.coef_names, vec!["a", "b"]);

    let probabilities = pairwise_probability(&[0, 2], &[1, 0], &model.coefficients).unwrap();
    assert!(probabilities[0] > 0.5);
    assert!(probabilities[1] < 0.5);
}

#[test]
fn rejects_invalid_rankings_and_coefficients() {
    assert!(fit(&[], &[], 1e-10, 100).is_err());
    assert!(
        {
            let r = rankings();
            fit(&r, &vec![1.0; r.len()], 0.0, 100)
        }
        .is_err()
    );
    assert!(
        {
            let r = rankings();
            fit(&r, &vec![1.0; r.len()], 1e-10, 0)
        }
        .is_err()
    );
    assert!(
        {
            let r = vec![vec!["a".to_string()]];
            fit(&r, &[1.0], 1e-10, 100)
        }
        .is_err()
    );

    let rows = rankings();
    let model = fit(&rows, &vec![1.0; rows.len()], 1e-10, 100).unwrap();
    assert!(log_prob(&rows, &model.items, &[]).is_err());
    let other = vec![vec!["a".to_string()], vec!["z".to_string()]];
    assert!(log_prob(&other, &model.items, &model.coefficients).is_err());
    assert!(pairwise_probability(&[0], &[1], &[f64::NAN]).is_err());
}

#[test]
fn partial_rankings_union_items_and_sum_to_log_likelihood() {
    let rows = vec![
        vec!["a".to_string()],
        vec!["a".to_string()],
        vec!["b".to_string()],
        vec!["b".to_string(), "c".to_string()],
    ];
    let model = fit(&rows, &vec![1.0; rows.len()], 1e-10, 100).unwrap();

    assert_eq!(model.items, ["a", "b", "c"]);
    let terms = log_prob(&rows, &model.items, &model.coefficients).unwrap();
    let sum: f64 = terms.iter().sum();
    assert!((sum - model.log_likelihood).abs() < 1e-8);
    assert!(terms.iter().all(|term| term.is_finite() && *term <= 0.0));
}

#[test]
fn sampling_is_reproducible_and_complete() {
    let model = {
        let r = rankings();
        fit(&r, &vec![1.0; r.len()], 1e-10, 100)
    }
    .unwrap();
    let first = sample(&model.items, &model.coefficients, 5, 42).unwrap();
    assert_eq!(
        first,
        sample(&model.items, &model.coefficients, 5, 42).unwrap()
    );
    for ranking in &first {
        assert_eq!(ranking.len(), model.items.len());
    }
    assert!(sample(&model.items, &model.coefficients, 1, 1).is_ok());
}

#[test]
fn log_prob_sums_to_log_likelihood() {
    let rows = vec![
        vec!["a".to_string(), "b".to_string(), "c".to_string()],
        vec!["a".to_string(), "c".to_string(), "b".to_string()],
        vec!["b".to_string(), "a".to_string(), "c".to_string()],
    ];
    let model = fit(&rows, &vec![1.0; rows.len()], 1e-10, 100).unwrap();
    let terms = log_prob(&rows, &model.items, &model.coefficients).unwrap();
    let sum: f64 = terms.iter().sum();
    assert!((sum - model.log_likelihood).abs() < 1e-8);
}

#[test]
fn recover_strongest_item() {
    let rows = vec![
        vec!["a".to_string(), "b".to_string()],
        vec!["a".to_string(), "b".to_string()],
        vec!["a".to_string(), "b".to_string()],
        vec!["b".to_string(), "a".to_string()],
    ];
    let model = fit(&rows, &vec![1.0; rows.len()], 1e-10, 100).unwrap();
    assert!(model.coefficients[0] > 0.0);
    assert!(model.converged);
}

#[test]
fn extreme_coefficients_stay_normalized() {
    let coefficients = vec![100.0, 0.0];
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let rows = vec![vec!["a".to_string(), "b".to_string(), "c".to_string()]];

    let terms = log_prob(&rows, &items, &coefficients).unwrap();
    assert!(terms[0] <= 0.0);
    assert!(terms[0].exp() <= 1.0 + 1e-10);

    let stronger = pairwise_probability(&[0], &[2], &coefficients).unwrap();
    let weaker = pairwise_probability(&[2], &[0], &coefficients).unwrap();
    assert!((stronger[0] - 1.0).abs() < 1e-10);
    assert!(weaker[0] < 1e-10);
}
