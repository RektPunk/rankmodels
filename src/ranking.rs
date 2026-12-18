use std::collections::HashMap;

use crate::constants::{MIN_ITEMS, MIN_ITEMS_ERROR, WEIGHTS_RANGE};

const WEIGHTS_LENGTH: &str = "weights must match the number of rankings";
const MISSING_RANKINGS: &str = "rankings must contain at least one ranking";
const SAME_ITEMS: &str = "each ranking must contain the same items";
const DUPLICATE_ITEMS: &str = "rankings must not contain duplicate items";
const EMPTY_RANKING: &str = "each ranking must contain at least one item";
const UNKNOWN_ITEM: &str = "ranking contains an unknown item";
const UNIQUE_ITEMS: &str = "items must be unique";

/// Canonicalize the first ranking into a sorted item list and encode every ranking against it.
pub(crate) fn encode_rankings(
    rankings: &[Vec<String>],
) -> Result<(Vec<String>, Vec<Vec<usize>>), String> {
    let first = rankings.first().ok_or(MISSING_RANKINGS)?;
    if first.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }

    let mut items = first.clone();
    items.sort();
    if items.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(DUPLICATE_ITEMS.to_string());
    }
    let encoded = encode_against(rankings, &items)?;
    Ok((items, encoded))
}

/// Encode rankings against a fixed item order, validating membership and uniqueness.
pub(crate) fn encode_against(
    rankings: &[Vec<String>],
    items: &[String],
) -> Result<Vec<Vec<usize>>, String> {
    let index = index_items(items)?;
    rankings
        .iter()
        .map(|ranking| encode_one(ranking, &index))
        .collect()
}

/// Build a lookup from item name to canonical position.
pub(crate) fn index_items(items: &[String]) -> Result<HashMap<&str, usize>, String> {
    let mut index = HashMap::with_capacity(items.len());
    for (position, item) in items.iter().enumerate() {
        if index.insert(item.as_str(), position).is_some() {
            return Err(UNIQUE_ITEMS.to_string());
        }
    }
    Ok(index)
}

/// Encode one ranking against an already-built index.
pub(crate) fn encode_one(
    ranking: &[String],
    index: &HashMap<&str, usize>,
) -> Result<Vec<usize>, String> {
    if ranking.len() != index.len() {
        return Err(SAME_ITEMS.to_string());
    }
    let mut seen = vec![false; index.len()];
    let mut encoded = Vec::with_capacity(ranking.len());
    for item in ranking {
        let position = index.get(item.as_str()).ok_or(SAME_ITEMS)?;
        if seen[*position] {
            return Err(DUPLICATE_ITEMS.to_string());
        }
        seen[*position] = true;
        encoded.push(*position);
    }
    Ok(encoded)
}

/// Canonicalize the union of all ranked items and encode possibly partial rankings.
pub(crate) fn encode_partial_rankings(
    rankings: &[Vec<String>],
) -> Result<(Vec<String>, Vec<Vec<usize>>), String> {
    if rankings.is_empty() {
        return Err(MISSING_RANKINGS.to_string());
    }

    let mut items: Vec<String> = rankings.iter().flatten().cloned().collect();
    items.sort();
    items.dedup();
    if items.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }

    let encoded = encode_partial_against(rankings, &items)?;
    Ok((items, encoded))
}

/// Encode possibly partial rankings against a fixed item order.
pub(crate) fn encode_partial_against(
    rankings: &[Vec<String>],
    items: &[String],
) -> Result<Vec<Vec<usize>>, String> {
    let index = index_items(items)?;
    rankings
        .iter()
        .map(|ranking| encode_partial_one(ranking, &index))
        .collect()
}

/// Encode one ranking that may omit items but must not repeat them.
pub(crate) fn encode_partial_one(
    ranking: &[String],
    index: &HashMap<&str, usize>,
) -> Result<Vec<usize>, String> {
    if ranking.is_empty() {
        return Err(EMPTY_RANKING.to_string());
    }
    let mut seen = vec![false; index.len()];
    let mut encoded = Vec::with_capacity(ranking.len());
    for item in ranking {
        let position = index.get(item.as_str()).ok_or(UNKNOWN_ITEM)?;
        if seen[*position] {
            return Err(DUPLICATE_ITEMS.to_string());
        }
        seen[*position] = true;
        encoded.push(*position);
    }
    Ok(encoded)
}

/// Check that every item appears once. Size limits stay model-specific.
pub(crate) fn validate_unique(items: &[String]) -> Result<(), String> {
    index_items(items).map(|_| ())
}

/// Check that weights match the number of items and are finite and non-negative.
pub(crate) fn validate_weights(weights: &[f64], n: usize) -> Result<(), String> {
    if weights.len() != n {
        return Err(WEIGHTS_LENGTH.to_string());
    }
    if weights
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(WEIGHTS_RANGE.to_string());
    }
    Ok(())
}

/// Count, for each ordered pair, how often the first item is ranked above the second.
/// Rankings may be partial top-k lists over a fixed item universe:
/// items listed earlier beat later listed items, and every listed item beats every unlisted item.
/// Unlisted items are treated as an unordered tail, so no win is recorded between them.
pub(crate) fn pairwise_wins(
    encoded: &[Vec<usize>],
    n_items: usize,
    weights: &[f64],
) -> Vec<Vec<f64>> {
    let mut wins = vec![vec![0.0_f64; n_items]; n_items];
    let mut seen = vec![false; n_items];
    let mut tail = Vec::new();
    for (ranking, &weight) in encoded.iter().zip(weights) {
        seen.fill(false);
        for (position, &first) in ranking.iter().enumerate() {
            seen[first] = true;
            for &second in ranking.iter().skip(position + 1) {
                wins[first][second] += weight;
            }
        }
        // In a top-k ranking, every ranked item beats every unranked item.
        if ranking.len() < n_items {
            tail.clear();
            tail.extend((0..n_items).filter(|&item| !seen[item]));
            for &first in ranking {
                let row = &mut wins[first];
                for &second in &tail {
                    row[second] += weight;
                }
            }
        }
    }
    wins
}

#[cfg(test)]
mod tests {
    use super::{
        encode_against, encode_partial_rankings, encode_rankings, pairwise_wins, validate_unique,
    };

    fn rows(values: &[&[&str]]) -> Vec<Vec<String>> {
        values
            .iter()
            .map(|row| row.iter().map(|item| (*item).to_string()).collect())
            .collect()
    }

    #[test]
    fn encode_rankings_sorts_items_and_preserves_order() {
        let (items, encoded) = encode_rankings(&rows(&[&["b", "a"], &["a", "b"]])).unwrap();
        assert_eq!(items, ["a", "b"]);
        assert_eq!(encoded, [vec![1, 0], vec![0, 1]]);
    }

    #[test]
    fn encoding_rejects_unknown_and_duplicate_items() {
        let items = vec!["a".to_string(), "b".to_string()];
        assert_eq!(
            encode_against(&rows(&[&["a", "c"]]), &items),
            Err("each ranking must contain the same items".to_string())
        );
        assert_eq!(
            encode_against(&rows(&[&["a", "a"]]), &items),
            Err("rankings must not contain duplicate items".to_string())
        );
        assert_eq!(
            validate_unique(&["a".to_string(), "a".to_string()]),
            Err("items must be unique".to_string())
        );
    }

    #[test]
    fn pairwise_wins_counts_ranked_pairs() {
        let encoded = vec![vec![0, 1, 2], vec![2, 0, 1]];
        let wins = pairwise_wins(&encoded, 3, &[1.0, 1.0]);
        assert_eq!(wins[0][1], 2.0);
        assert_eq!(wins[2][0], 1.0);
        assert_eq!(wins[1][2], 1.0);
        assert_eq!(wins[1][0], 0.0);
    }

    #[test]
    fn pairwise_wins_treats_unlisted_as_topk_tail() {
        // items 0:a,1:b,2:c,3:d ; ranking [a, c] means a>c, a>b, a>d, c>b, c>d
        let encoded = vec![vec![0, 2]];
        let wins = pairwise_wins(&encoded, 4, &[1.0]);
        assert_eq!(wins[0][2], 1.0);
        assert_eq!(wins[0][1], 1.0);
        assert_eq!(wins[0][3], 1.0);
        assert_eq!(wins[2][1], 1.0);
        assert_eq!(wins[2][3], 1.0);
        // unlisted items b,d have no observed order between them
        assert_eq!(wins[1][3], 0.0);
        assert_eq!(wins[3][1], 0.0);
        // no reverse wins
        assert_eq!(wins[1][0], 0.0);
        assert_eq!(wins[3][0], 0.0);
    }

    #[test]
    fn encode_partial_rankings_unions_items_and_keeps_subsets() {
        let (items, encoded) =
            encode_partial_rankings(&rows(&[&["b", "a"], &["c"], &["a", "d"]])).unwrap();
        assert_eq!(items, ["a", "b", "c", "d"]);
        assert_eq!(encoded, [vec![1, 0], vec![2], vec![0, 3]]);
    }

    #[test]
    fn encode_partial_rankings_rejects_empty_and_duplicate_rows() {
        assert_eq!(
            encode_partial_rankings(&rows(&[&["a", "b"], &[]])),
            Err("each ranking must contain at least one item".to_string())
        );
        assert_eq!(
            encode_partial_rankings(&rows(&[&["a", "a", "b"]])),
            Err("rankings must not contain duplicate items".to_string())
        );
        assert_eq!(
            encode_partial_rankings(&rows(&[&["a"], &["a"]])),
            Err("at least two items are required".to_string())
        );
    }
}
