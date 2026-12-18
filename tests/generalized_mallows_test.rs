use rankmodels::generalized_mallows::model::{fit, log_prob};
use rankmodels::generalized_mallows::sampling::sample;

fn rankings(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|row| row.iter().map(|item| (*item).to_string()).collect())
        .collect()
}

fn perms(values: &mut [String], at: usize, out: &mut Vec<Vec<String>>) {
    if at == values.len() {
        out.push(values.to_vec());
        return;
    }
    for i in at..values.len() {
        values.swap(at, i);
        perms(values, at + 1, out);
        values.swap(at, i);
    }
}

#[test]
fn perfect_consensus_fits_zero_at_every_stage() {
    let data = rankings(&[&["a", "b", "c"], &["a", "b", "c"]]);
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();

    assert_eq!(fitted.center, ["a", "b", "c"]);
    assert_eq!(fitted.phi, [0.0, 0.0]);
    assert_eq!(fitted.log_likelihood, 0.0);
    assert_eq!(
        log_prob(&data, &fitted.center, &fitted.phi).unwrap(),
        [0.0, 0.0]
    );
}

#[test]
fn uniform_rankings_fit_uniform_stage_parameters() {
    let center = ["a", "b", "c"].map(str::to_string);
    let mut all = Vec::new();
    perms(&mut center.clone(), 0, &mut all);
    let fitted = fit(&all, &vec![1.0; all.len()]).unwrap();

    assert_eq!(fitted.phi, [1.0, 1.0]);
    assert!((fitted.log_likelihood + 6.0 * 6.0_f64.ln()).abs() < 1e-12);
    let probabilities = log_prob(&all, &fitted.center, &fitted.phi).unwrap();
    assert!(
        probabilities
            .iter()
            .all(|value| (*value + 6.0_f64.ln()).abs() < 1e-12)
    );
}

#[test]
fn log_prob_uses_each_stages_inversion_parameter() {
    let center = ["a", "b", "c"].map(str::to_string);
    let reverse = rankings(&[&["c", "b", "a"]]);
    let phi = [0.5, 0.25];
    let actual = log_prob(&reverse, &center, &phi).unwrap()[0];
    let expected = 2.0 * 0.5_f64.ln() + 0.25_f64.ln()
        - (1.0 + 0.5 + 0.5_f64.powi(2)).ln()
        - (1.0_f64 + 0.25).ln();
    assert!((actual - expected).abs() < 1e-12);
}

#[test]
fn fit_recovers_known_heterogeneous_stage_parameters() {
    let center = ["a", "b", "c"].map(str::to_string);
    let truth = [0.5, 0.25];
    let mut all = Vec::new();
    perms(&mut center.clone(), 0, &mut all);
    let probabilities = log_prob(&all, &center, &truth).unwrap();
    let data: Vec<Vec<String>> = all
        .into_iter()
        .zip(probabilities)
        .flat_map(|(ranking, log_probability)| {
            std::iter::repeat_n(ranking, (35.0 * log_probability.exp()).round() as usize)
        })
        .collect();

    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(fitted.center, center);
    for (actual, expected) in fitted.phi.iter().zip(truth) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn fit_refines_center_for_stage_weighted_data() {
    let center = ["item001", "item002", "item000"].map(str::to_string);
    let data = sample(&center, &[0.85, 0.15], 2000, 1603).unwrap();
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();

    assert_eq!(fitted.center, center);
}

#[test]
fn fit_rejects_empty_incomplete_and_duplicate_rankings() {
    assert!(fit(&[] as &[Vec<String>], &[] as &[f64]).is_err());
    assert!(fit(&[Vec::<String>::new()], &[1.0f64]).is_err());
    assert!(
        {
            let __r = rankings(&[&["a", "a"]]);
            fit(&__r, &vec![1.0f64; __r.len()])
        }
        .is_err()
    );
    assert!(
        {
            let __r = rankings(&[&["a", "b"], &["a", "c"]]);
            fit(&__r, &vec![1.0f64; __r.len()])
        }
        .is_err()
    );
    assert!(
        {
            let __r = rankings(&[&["a", "b"], &["a"]]);
            fit(&__r, &vec![1.0f64; __r.len()])
        }
        .is_err()
    );
}

#[test]
fn log_prob_rejects_invalid_centers_and_stage_parameters() {
    let data = rankings(&[&["a", "b"]]);
    assert!(log_prob(&data, &[], &[]).is_err());
    assert!(log_prob(&data, &rankings(&[&["a", "a"]])[0], &[0.5]).is_err());
    assert!(log_prob(&data, &data[0], &[]).is_err());
    for value in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(log_prob(&data, &data[0], &[value]).is_err());
    }
}

#[test]
fn fit_is_invariant_to_input_order() {
    let first = rankings(&[&["a", "b", "c"], &["b", "a", "c"], &["a", "c", "b"]]);
    let second = rankings(&[&["a", "c", "b"], &["a", "b", "c"], &["b", "a", "c"]]);
    let first_fit = fit(&first, &vec![1.0; first.len()]).unwrap();
    let second_fit = fit(&second, &vec![1.0; second.len()]).unwrap();

    assert_eq!(first_fit.center, second_fit.center);
    assert_eq!(first_fit.phi, second_fit.phi);
    assert!((first_fit.log_likelihood - second_fit.log_likelihood).abs() < 1e-12);
}

#[test]
fn fit_log_likelihood_uses_center_relative_order() {
    let data = rankings(&[&["c", "a", "b"], &["c", "a", "b"]]);
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();

    assert_eq!(fitted.center, ["c", "a", "b"]);
    assert_eq!(fitted.phi, [0.0, 0.0]);
    assert_eq!(fitted.log_likelihood, 0.0);
}

#[test]
fn fit_log_likelihood_matches_log_prob_for_non_sorted_center() {
    let data = rankings(&[&["c", "a", "b"], &["c", "b", "a"], &["a", "c", "b"]]);
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();
    let expected: f64 = log_prob(&data, &fitted.center, &fitted.phi)
        .unwrap()
        .iter()
        .sum();

    assert!((fitted.log_likelihood - expected).abs() < 1e-12);
}

#[test]
fn log_prob_is_finite_for_tight_dispersion_and_many_items() {
    let center: Vec<String> = (0..200).map(|index| format!("i{index:03}")).collect();
    let phi = vec![1e-3; center.len() - 1];
    let actual = log_prob(std::slice::from_ref(&center), &center, &phi).unwrap()[0];
    let expected: f64 = (0..center.len() - 1)
        .map(|stage| {
            let max_inversions = center.len() - stage - 1;
            (0..=max_inversions)
                .map(|k| phi[stage].powi(k as i32))
                .sum::<f64>()
                .ln()
        })
        .sum();

    assert!(actual.is_finite());
    assert!((actual + expected).abs() < 1e-9);
}

#[test]
fn fit_is_finite_for_near_perfect_data_with_many_items() {
    let center: Vec<String> = (0..120).map(|index| format!("i{index:03}")).collect();
    let mut swapped = center.clone();
    swapped.swap(0, 1);
    let mut data = vec![center; 999];
    data.push(swapped);

    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();
    let recomputed: f64 = log_prob(&data, &fitted.center, &fitted.phi)
        .unwrap()
        .iter()
        .sum();

    assert!(fitted.log_likelihood.is_finite());
    assert!(recomputed.is_finite());
    assert!((fitted.log_likelihood - recomputed).abs() < 1e-9);
}

#[test]
fn fit_supports_more_than_exact_center_limit() {
    let center: Vec<String> = (0..21).map(|index| format!("i{index:02}")).collect();
    let data = vec![center.clone(); 3];
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();

    assert_eq!(fitted.center, center);
    assert_eq!(fitted.phi, vec![0.0; 20]);
    assert_eq!(fitted.log_likelihood, 0.0);
}

#[test]
fn sampling_rejects_invalid_inputs_and_accepts_zero_samples() {
    let center = ["a", "b", "c"].map(str::to_string);
    let duplicate = ["a", "a"].map(str::to_string);
    assert!(sample(&[], &[], 1, 0).is_err());
    assert!(sample(&duplicate, &[0.5], 1, 0).is_err());
    assert!(sample(&center, &[0.5], 1, 0).is_err());
    for value in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(sample(&center, &[value, 0.5], 1, 0).is_err());
    }
    assert!(sample(&center, &[0.5, 0.5], 0, 0).unwrap().is_empty());
}

#[test]
fn probabilities_normalize_for_every_four_item_ranking() {
    let center = ["a", "b", "c", "d"].map(str::to_string);
    let mut all = Vec::new();
    perms(&mut center.clone(), 0, &mut all);
    for phi in [vec![0.0, 0.2, 0.8], vec![0.3, 0.7, 1.0], vec![1.0; 3]] {
        let lp = log_prob(&all, &center, &phi).unwrap();
        let total: f64 = lp.iter().map(|x| x.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12, "phi={phi:?}, total={total}");
    }
}

#[test]
fn sampling_is_reproducible_and_respects_zero_dispersion_stages() {
    let center = ["a", "b", "c", "d"].map(str::to_string);
    let phi = [0.0, 0.0, 0.9];
    let first = sample(&center, &phi, 100, 19).unwrap();
    assert_eq!(first, sample(&center, &phi, 100, 19).unwrap());
    assert!(first.iter().all(|r| r[..2] == center[..2]));
}

#[test]
fn sampled_frequencies_match_the_model_probabilities() {
    let center = ["a", "b", "c"].map(str::to_string);
    let phi = [0.2, 0.8];
    let mut all = Vec::new();
    perms(&mut center.clone(), 0, &mut all);
    let expected = log_prob(&all, &center, &phi)
        .unwrap()
        .into_iter()
        .map(f64::exp)
        .collect::<Vec<_>>();
    let draws = sample(&center, &phi, 30_000, 31).unwrap();
    for (ranking, probability) in all.iter().zip(expected) {
        let observed = draws.iter().filter(|draw| *draw == ranking).count() as f64 / 30_000.0;
        assert!((observed - probability).abs() < 0.012);
    }
}

#[test]
fn fit_estimates_different_stage_dispersion_from_generated_data() {
    let center = ["a", "b", "c", "d"].map(str::to_string);
    let truth = [0.15, 0.4, 0.85];
    let data = sample(&center, &truth, 40_000, 77).unwrap();
    let fitted = fit(&data, &vec![1.0; data.len()]).unwrap();
    assert_eq!(fitted.center, center);
    for (estimate, target) in fitted.phi.iter().zip(truth) {
        assert!(
            (estimate - target).abs() < 0.04,
            "got {}, expected {target}",
            estimate
        );
    }
}
