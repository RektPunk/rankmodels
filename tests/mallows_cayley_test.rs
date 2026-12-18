use rankmodels::mallows_cayley::model::{fit, log_prob};
use rankmodels::mallows_cayley::sampling::sample;

fn rankings(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|row| row.iter().map(|item| (*item).to_string()).collect())
        .collect()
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

fn cayley_distance(ranking: &[String], center: &[String]) -> f64 {
    let positions: Vec<usize> = ranking
        .iter()
        .map(|item| center.iter().position(|value| value == item).unwrap())
        .collect();
    let mut visited = vec![false; positions.len()];
    let mut cycles = 0;
    for start in 0..positions.len() {
        if visited[start] {
            continue;
        }
        cycles += 1;
        let mut current = start;
        while !visited[current] {
            visited[current] = true;
            current = positions[current];
        }
    }
    (positions.len() - cycles) as f64
}

fn total_distance(rankings: &[Vec<String>], center: &[String]) -> f64 {
    rankings
        .iter()
        .map(|ranking| cayley_distance(ranking, center))
        .sum()
}

#[test]
fn exact_consensus_and_zero_dispersion() {
    let data = rankings(&[&["a", "b", "c"], &["a", "b", "c"]]);
    let fit = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(fit.center, vec!["a", "b", "c"]);
    assert_eq!(fit.distance, 0 as f64);
    assert_eq!(fit.phi, 0.0);
    assert_eq!(fit.log_likelihood, 0.0);
}

#[test]
fn uniform_sample_has_uniform_dispersion() {
    let data = rankings(&[
        &["a", "b", "c"],
        &["a", "c", "b"],
        &["b", "a", "c"],
        &["b", "c", "a"],
        &["c", "a", "b"],
        &["c", "b", "a"],
    ]);
    let fit = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(fit.phi, 1.0);
    assert_eq!(fit.distance, 7 as f64);
    assert!((fit.log_likelihood + 6.0_f64.ln() * 6.0).abs() < 1e-12);
}

#[test]
fn log_prob_matches_cayley_distance() {
    let center = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let rows = rankings(&[&["a", "b", "c"], &["c", "b", "a"]]);
    let actual = log_prob(&rows, &center, 0.5).unwrap();
    let log_z = (2.0_f64 * 1.5_f64).ln();
    assert!((actual[0] + log_z).abs() < 1e-12);
    assert!((actual[1] - (0.5_f64.ln() - log_z)).abs() < 1e-12);
}

#[test]
fn rejects_incomplete_and_duplicate_rankings() {
    let incomplete = rankings(&[&["a", "b"], &["a", "c"]]);
    assert!(fit(&incomplete, &vec![1.0; incomplete.len()]).is_err());

    let duplicate = rankings(&[&["a", "a"]]);
    assert!(fit(&duplicate, &vec![1.0; duplicate.len()]).is_err());
}

#[test]
fn cayley_normalizer_sums_to_one() {
    let center = vec![
        "c".to_string(),
        "a".to_string(),
        "d".to_string(),
        "b".to_string(),
    ];
    let mut all_rankings = Vec::new();
    permutations(&mut center.clone(), 0, &mut all_rankings);
    for phi in [0.0, 0.2, 0.7, 1.0] {
        let probabilities = log_prob(&all_rankings, &center, phi).unwrap();
        let total: f64 = probabilities.iter().map(|log_p| log_p.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12, "phi={phi}: total={total}");
    }
}

#[test]
fn exact_center_matches_brute_force_minimum() {
    let data = rankings(&[
        &["a", "b", "c", "d"],
        &["b", "a", "d", "c"],
        &["b", "c", "a", "d"],
        &["c", "a", "d", "b"],
    ]);
    let actual = fit(&data, &vec![1.0; data.len()]).unwrap();
    let mut candidates = vec!["a", "b", "c", "d"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let mut all_centers = Vec::new();
    permutations(&mut candidates, 0, &mut all_centers);
    let minimum = all_centers
        .iter()
        .map(|center| total_distance(&data, center))
        .min_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();
    assert_eq!(actual.distance, minimum);
    assert_eq!(total_distance(&data, &actual.center), minimum);
}

#[test]
fn accepts_multiple_optimal_centers() {
    let data = rankings(&[&["a", "b"], &["b", "a"]]);
    let actual = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(actual.distance, 1 as f64);
    assert!(
        actual.center == rankings(&[&["a", "b"]])[0]
            || actual.center == rankings(&[&["b", "a"]])[0]
    );
}

#[test]
fn zero_phi_assigns_zero_probability_to_non_center() {
    let center = rankings(&[&["a", "b", "c"]])[0].clone();
    let data = rankings(&[&["a", "b", "c"], &["c", "b", "a"]]);
    let actual = log_prob(&data, &center, 0.0).unwrap();
    assert_eq!(actual[0], 0.0);
    assert_eq!(actual[1], f64::NEG_INFINITY);
}

#[test]
fn rejects_invalid_phi() {
    let center = rankings(&[&["a", "b"]])[0].clone();
    let data = rankings(&[&["a", "b"]]);
    for phi in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(log_prob(&data, &center, phi).is_err());
    }
}

#[test]
fn fit_is_invariant_to_input_order() {
    let first = rankings(&[&["a", "b", "c"], &["b", "a", "c"], &["a", "c", "b"]]);
    let second = rankings(&[&["a", "c", "b"], &["a", "b", "c"], &["b", "a", "c"]]);
    let first_fit = fit(&first, &vec![1.0; first.len()]).unwrap();
    let second_fit = fit(&second, &vec![1.0; second.len()]).unwrap();
    assert_eq!(first_fit.center, second_fit.center);
    assert_eq!(first_fit.distance, second_fit.distance);
    assert!((first_fit.phi - second_fit.phi).abs() < 1e-12);
    assert!((first_fit.log_likelihood - second_fit.log_likelihood).abs() < 1e-12);
}

#[test]
fn recovers_known_phi_from_exact_cayley_frequencies() {
    let center = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let mut data = Vec::new();
    let mut all = Vec::new();
    permutations(&mut center.clone(), 0, &mut all);
    for ranking in all {
        let distance = cayley_distance(&ranking, &center);
        let count = [4, 2, 1][distance as usize];
        for _ in 0..count {
            data.push(ranking.clone());
        }
    }
    let actual = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(actual.center, center);
    assert!((actual.phi - 0.5).abs() < 1e-12);
}

#[test]
fn rejects_empty_rankings() {
    assert!(fit(&[] as &[Vec<String>], &[] as &[f64]).is_err());
    assert!(fit(&[Vec::<String>::new()], &[1.0f64]).is_err());
}

#[test]
fn log_prob_is_uniform_at_phi_one() {
    let center = rankings(&[&["a", "b", "c"]])[0].clone();
    let data = rankings(&[&["a", "b", "c"], &["c", "b", "a"], &["b", "c", "a"]]);
    let actual = log_prob(&data, &center, 1.0).unwrap();
    let expected = -(6.0_f64).ln();
    for value in actual {
        assert!((value - expected).abs() < 1e-12);
    }
}

#[test]
fn rejects_invalid_center() {
    let data = rankings(&[&["a", "b"]]);
    assert!(log_prob(&data, &[], 0.5).is_err());

    let duplicate = rankings(&[&["a", "a"]])[0].clone();
    assert!(log_prob(&data, &duplicate, 0.5).is_err());
}

#[test]
fn fit_supports_more_than_exact_item_limit() {
    let items: Vec<String> = (0..21).map(|index| format!("i{index:02}")).collect();
    let data = vec![items.clone(); 3];

    let fit = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(fit.center, items);
    assert_eq!(fit.distance, 0 as f64);
    assert_eq!(fit.phi, 0.0);
    let probabilities = log_prob(&data, &fit.center, fit.phi).unwrap();
    assert!(probabilities.iter().all(|value| *value == 0.0));
}

#[test]
fn small_rankings_recover_consensus() {
    let data = rankings(&[&["a", "b", "c"], &["a", "b", "c"], &["b", "a", "c"]]);
    let fit = fit(&data, &vec![1.0; data.len()]).unwrap();

    assert_eq!(fit.center, vec!["a", "b", "c"]);
    assert_eq!(fit.distance, 1 as f64);
}

#[test]
fn approximate_fit_recovers_center_from_perturbed_rankings() {
    let center: Vec<String> = (0..20).map(|index| format!("i{index:02}")).collect();
    let data: Vec<Vec<String>> = (0..12)
        .map(|index| {
            let mut ranking = center.clone();
            let first = (index * 2) % 20;
            let second = (first + 7) % 20;
            ranking.swap(first, second);
            ranking
        })
        .collect();

    let fit = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(fit.center, center);
    assert_eq!(fit.distance, 12 as f64);
}

#[test]
fn sampling_is_reproducible_and_returns_complete_rankings() {
    let center = rankings(&[&["a", "b", "c"]])[0].clone();
    let first = sample(&center, 0.5, 20, 42).unwrap();
    let second = sample(&center, 0.5, 20, 42).unwrap();

    assert_eq!(first, second);
    assert_eq!(first.len(), 20);
    for ranking in first {
        let unique: std::collections::HashSet<_> = ranking.iter().collect();
        assert_eq!(ranking.len(), center.len());
        assert_eq!(unique.len(), center.len());
    }
}

#[test]
fn zero_phi_sampling_returns_the_center() {
    let center = rankings(&[&["c", "a", "b"]])[0].clone();
    let draws = sample(&center, 0.0, 10, 7).unwrap();

    assert!(draws.iter().all(|ranking| ranking == &center));
}

#[test]
fn sampling_distribution_matches_the_fitted_likelihood() {
    let center = rankings(&[&["c", "a", "b"]])[0].clone();
    let mut all = Vec::new();
    permutations(&mut center.clone(), 0, &mut all);

    let draws = sample(&center, 0.5, 60_000, 11).unwrap();
    let mut counts = vec![0_u64; all.len()];
    for draw in draws {
        let index = all.iter().position(|ranking| ranking == &draw).unwrap();
        counts[index] += 1;
    }
    assert_eq!(counts.iter().sum::<u64>(), 60_000);

    let probabilities = log_prob(&all, &center, 0.5).unwrap();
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
fn fit_recovers_sampled_center_and_dispersion() {
    let center: Vec<String> = (0..8).map(|index| format!("i{index:02}")).collect();
    let data = sample(&center, 0.5, 4000, 27).unwrap();
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();

    assert_eq!(fitted.center, center);
    assert!((fitted.phi - 0.5).abs() < 0.05);
}

#[test]
fn sampling_rejects_invalid_arguments() {
    let center = rankings(&[&["a", "b"]])[0].clone();
    let duplicate = rankings(&[&["a", "a"]])[0].clone();

    assert!(sample(&[], 0.5, 1, 0).is_err());
    assert!(sample(&duplicate, 0.5, 1, 0).is_err());
    for phi in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(sample(&center, phi, 1, 0).is_err());
    }
    assert!(sample(&center, 0.5, 0, 0).unwrap().is_empty());
}
