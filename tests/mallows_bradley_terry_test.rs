use std::collections::HashSet;

use rankmodels::mallows_bradley_terry::model::{fit, log_prob};
use rankmodels::mallows_bradley_terry::sampling::sample;

fn rankings() -> Vec<Vec<String>> {
    [
        vec!["a", "b", "c"],
        vec!["a", "c", "b"],
        vec!["b", "a", "c"],
        vec!["a", "b", "c"],
    ]
    .into_iter()
    .map(|ranking| ranking.into_iter().map(str::to_string).collect())
    .collect()
}

#[test]
fn fit_estimates_pairwise_probabilities_from_wins() {
    let model = {
        let __r = rankings();
        fit(&__r, &vec![1.0f64; __r.len()])
    }
    .unwrap();

    assert_eq!(model.items, vec!["a", "b", "c"]);
    assert_eq!(model.n_rankings, 4);
    assert!(model.probabilities[0][1] > 0.5);
    assert!(model.probabilities[0][2] > 0.5);
    assert!(model.probabilities[1][2] > 0.5);
    assert!((model.probabilities[0][1] - 7.5 / 12.0).abs() < 1e-12);
    assert!((model.probabilities[0][2] - 7.5 / 9.0).abs() < 1e-12);
    assert!((model.probabilities[1][2] - 4.5 / 6.0).abs() < 1e-12);
    assert!((model.probabilities[0][1] + model.probabilities[1][0] - 1.0).abs() < 1e-12);
}

#[test]
fn abilities_are_normalized_and_define_pairwise_probabilities() {
    let model = {
        let __r = rankings();
        fit(&__r, &vec![1.0f64; __r.len()])
    }
    .unwrap();

    let total: f64 = model.abilities.iter().sum();
    assert!((total - 1.0).abs() < 1e-12);
    assert!(model.abilities[0] > model.abilities[1]);
    assert!(model.abilities[1] > model.abilities[2]);
    for first in 0..model.items.len() {
        for second in 0..model.items.len() {
            if first != second {
                let expected =
                    model.abilities[first] / (model.abilities[first] + model.abilities[second]);
                assert!((model.probabilities[first][second] - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn log_prob_matches_pairwise_product_and_likelihood() {
    let rows = rankings();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();
    let terms = log_prob(&rows, &model.items, &model.probabilities).unwrap();

    let expected =
        (model.probabilities[0][1] * model.probabilities[0][2] * model.probabilities[1][2]).ln();
    assert!((terms[0] - expected).abs() < 1e-12);
    let sum: f64 = terms.iter().sum();
    assert!((sum - model.log_likelihood).abs() < 1e-12);
}

#[test]
fn rejects_invalid_rankings_and_mismatched_matrices() {
    assert!(fit(&[] as &[Vec<String>], &[] as &[f64]).is_err());
    assert!(fit(&[vec!["a".to_string()]], &[1.0f64]).is_err());

    let model = {
        let __r = rankings();
        fit(&__r, &vec![1.0f64; __r.len()])
    }
    .unwrap();
    let other = vec![vec!["a".to_string()], vec!["z".to_string()]];
    let err = log_prob(&other, &model.items, &model.probabilities).unwrap_err();
    assert!(err.contains("unknown item"));

    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let probabilities = vec![vec![0.5, 0.7], vec![0.3, 0.5]];
    let rows = vec![vec!["a".to_string(), "b".to_string(), "c".to_string()]];
    let error = log_prob(&rows, &items, &probabilities).unwrap_err();
    assert!(error.contains("probability matrix must match items"));
}

#[test]
fn partial_rankings_union_items_and_sum_to_log_likelihood() {
    let rows = vec![
        vec!["a".to_string()],
        vec!["a".to_string()],
        vec!["b".to_string()],
        vec!["b".to_string(), "c".to_string()],
    ];
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();

    assert_eq!(model.items, ["a", "b", "c"]);
    let terms = log_prob(&rows, &model.items, &model.probabilities).unwrap();
    let sum: f64 = terms.iter().sum();
    assert!((sum - model.log_likelihood).abs() < 1e-10);
    assert!(terms.iter().all(|term| term.is_finite() && *term <= 0.0));
}

#[test]
fn two_item_fit_matches_babington_smith_smoothing() {
    let rows: Vec<Vec<String>> = (0..10)
        .map(|index| {
            if index < 8 {
                vec!["a".to_string(), "b".to_string()]
            } else {
                vec!["b".to_string(), "a".to_string()]
            }
        })
        .collect();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();

    assert!((model.probabilities[0][1] - 8.5 / 11.0).abs() < 1e-12);
    assert!((model.probabilities[1][0] - 2.5 / 11.0).abs() < 1e-12);
}

#[test]
fn never_winning_item_still_gets_interior_probabilities() {
    let rows: Vec<Vec<String>> = (0..10)
        .map(|_| vec!["a".to_string(), "b".to_string(), "c".to_string()])
        .collect();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();

    for row in &model.probabilities {
        for &value in row {
            assert!(value > 0.0 && value < 1.0);
        }
    }
    assert!(model.probabilities[2][0] < 0.05);
}

#[test]
fn exact_sampling_is_reproducible_and_complete() {
    let model = {
        let __r = rankings();
        fit(&__r, &vec![1.0f64; __r.len()])
    }
    .unwrap();
    let first = sample(&model.probabilities, &model.items, 5, 42).unwrap();
    assert_eq!(
        first,
        sample(&model.probabilities, &model.items, 5, 42).unwrap()
    );
    for ranking in &first {
        assert_eq!(ranking.len(), model.items.len());
        let unique: HashSet<_> = ranking.iter().collect();
        assert_eq!(unique.len(), model.items.len());
    }
}

#[test]
fn large_item_set_uses_mcmc_sampling() {
    let items: Vec<String> = (0..25).map(|index| format!("p{index:02}")).collect();
    let rows: Vec<Vec<String>> = (0..6)
        .map(|index| {
            if index % 2 == 0 {
                items.clone()
            } else {
                let mut ranking = items.clone();
                ranking.reverse();
                ranking
            }
        })
        .collect();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();

    let first = sample(&model.probabilities, &model.items, 3, 11).unwrap();
    assert_eq!(
        first,
        sample(&model.probabilities, &model.items, 3, 11).unwrap()
    );
    for ranking in &first {
        assert_eq!(ranking.len(), items.len());
        let unique: HashSet<_> = ranking.iter().collect();
        assert_eq!(unique.len(), items.len());
    }
}
