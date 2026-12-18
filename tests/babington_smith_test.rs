use std::collections::HashSet;

use rankmodels::babington_smith::model::{fit, log_prob};
use rankmodels::babington_smith::sampling::sample;

fn rankings() -> Vec<Vec<String>> {
    [
        vec!["a", "b", "c"],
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
fn fit_recovers_pairwise_probabilities() {
    let rows = rankings();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();

    assert_eq!(model.items, vec!["a", "b", "c"]);
    assert!(model.probabilities[0][1] > 0.5);
    assert!((model.probabilities[0][1] + model.probabilities[1][0] - 1.0).abs() < 1e-10);
    assert_eq!(model.n_rankings, 5);
}

#[test]
fn log_prob_matches_pairwise_product() {
    let rows = rankings();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();
    let terms = log_prob(&rows, &model.items, &model.probabilities).unwrap();

    let expected =
        (model.probabilities[0][1] * model.probabilities[0][2] * model.probabilities[1][2]).ln();
    assert!((terms[0] - expected).abs() < 1e-10);
    let sum: f64 = terms.iter().sum();
    assert!((sum - model.log_likelihood).abs() < 1e-10);
}

#[test]
fn rejects_invalid_rankings() {
    assert!(fit(&[] as &[Vec<String>], &[] as &[f64]).is_err());
    assert!(fit(&[vec!["a".to_string()]], &[1.0f64]).is_err());
    let rows = rankings();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();
    let other = vec![vec!["a".to_string()], vec!["z".to_string()]];
    let err = log_prob(&other, &model.items, &model.probabilities).unwrap_err();
    assert!(err.contains("unknown item"));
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
fn log_prob_rejects_mismatched_items_and_probabilities() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let probabilities = vec![vec![0.5, 0.7], vec![0.3, 0.5]];
    let rows = vec![vec!["a".to_string(), "b".to_string(), "c".to_string()]];

    let error = log_prob(&rows, &items, &probabilities).unwrap_err();
    assert!(error.contains("probability matrix must match items"));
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

#[test]
fn fit_recovers_pairwise_probabilities_with_smoothing() {
    let rows: Vec<Vec<String>> = (0..10)
        .map(|_| vec!["a".to_string(), "b".to_string()])
        .collect();
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();
    assert!((model.probabilities[0][1] - 10.5 / 11.0).abs() < 1e-10);
    assert!((model.probabilities[1][0] - 0.5 / 11.0).abs() < 1e-10);
}

#[test]
fn log_prob_matches_pairwise_product_for_one_ranking() {
    let rows = vec![vec!["a".to_string(), "b".to_string(), "c".to_string()]];
    let model = fit(&rows, &vec![1.0; rows.len()]).unwrap();
    let terms = log_prob(&rows, &model.items, &model.probabilities).unwrap();
    let expected =
        (model.probabilities[0][1] * model.probabilities[0][2] * model.probabilities[1][2]).ln();
    assert!((terms[0] - expected).abs() < 1e-10);
}

#[test]
fn exact_sampler_returns_complete_rankings() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let probabilities = vec![
        vec![0.5, 0.7, 0.6],
        vec![0.3, 0.5, 0.55],
        vec![0.4, 0.45, 0.5],
    ];
    let rankings = sample(&probabilities, &items, 5, 7).unwrap();
    assert_eq!(rankings.len(), 5);
    for ranking in rankings {
        assert_eq!(ranking.len(), 3);
        let unique: HashSet<_> = ranking.iter().collect();
        assert_eq!(unique.len(), 3);
    }
}

#[test]
fn sampling_is_reproducible() {
    let items = vec!["a".to_string(), "b".to_string()];
    let probabilities = vec![vec![0.5, 0.8], vec![0.2, 0.5]];
    assert_eq!(
        sample(&probabilities, &items, 4, 42).unwrap(),
        sample(&probabilities, &items, 4, 42).unwrap()
    );
}

fn permutations(items: &[String]) -> Vec<Vec<String>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut result = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let mut rest = items.to_vec();
        rest.remove(index);
        for tail in permutations(&rest) {
            let mut ranking = vec![item.clone()];
            ranking.extend(tail);
            result.push(ranking);
        }
    }
    result
}

#[test]
fn sampling_distribution_matches_log_probability() {
    let items = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    // Deliberately non-0.5 diagonal: it carries no meaning and must not bias sampling.
    let probabilities = vec![
        vec![0.9, 0.8, 0.3],
        vec![0.2, 0.1, 0.6],
        vec![0.7, 0.4, 0.7],
    ];
    let all = permutations(&items);
    let terms = log_prob(&all, &items, &probabilities).unwrap();
    let weights: Vec<f64> = terms.iter().map(|value| value.exp()).collect();
    let total: f64 = weights.iter().sum();
    let expected: Vec<f64> = weights.iter().map(|value| value / total).collect();

    let n_samples = 60_000;
    let counts = sample(&probabilities, &items, n_samples, 11)
        .unwrap()
        .into_iter()
        .fold(vec![0_u64; all.len()], |mut counts, draw| {
            counts[all.iter().position(|ranking| ranking == &draw).unwrap()] += 1;
            counts
        });
    assert_eq!(counts.iter().sum::<u64>(), n_samples as u64);

    for (count, expected) in counts.iter().zip(expected) {
        let observed = *count as f64 / n_samples as f64;
        assert!(
            (observed - expected).abs() < 0.01,
            "expected={expected}, observed={observed}"
        );
    }
}
