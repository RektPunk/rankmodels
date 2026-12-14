use std::collections::HashMap;

use crate::constants::{MIN_ITEMS, min_items_error};

const MISSING_RANKINGS: &str = "rankings must contain at least one ranking";
const SAME_ITEMS: &str = "each ranking must contain the same items";
const DUPLICATE_ITEMS: &str = "rankings must not contain duplicate items";
const EMPTY_RANKING: &str = "each ranking must contain at least one item";
const UNKNOWN_ITEM: &str = "ranking contains an unknown item";
const UNIQUE_ITEMS: &str = "items must be unique";

/// Canonicalize the first ranking into a sorted item list and encode every
/// ranking against it. `model` is only used in the minimum-size error message.
pub(crate) fn encode_rankings(
    rankings: &[Vec<String>],
    model: &str,
) -> Result<(Vec<String>, Vec<Vec<usize>>), String> {
    let first = rankings.first().ok_or(MISSING_RANKINGS)?;
    if first.len() < MIN_ITEMS {
        return Err(min_items_error(model));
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
    model: &str,
) -> Result<(Vec<String>, Vec<Vec<usize>>), String> {
    if rankings.is_empty() {
        return Err(MISSING_RANKINGS.to_string());
    }

    let mut items: Vec<String> = rankings.iter().flatten().cloned().collect();
    items.sort();
    items.dedup();
    if items.len() < MIN_ITEMS {
        return Err(min_items_error(model));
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

/// Count, for each ordered pair, how often the first item is ranked above the second.
pub(crate) fn pairwise_wins(encoded: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let n_items = encoded.first().map_or(0, Vec::len);
    let mut wins = vec![vec![0_u64; n_items]; n_items];
    for ranking in encoded {
        for (position, &first) in ranking.iter().enumerate() {
            for &second in ranking.iter().skip(position + 1) {
                wins[first][second] += 1;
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
        let (items, encoded) = encode_rankings(&rows(&[&["b", "a"], &["a", "b"]]), "test").unwrap();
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
        let wins = pairwise_wins(&encoded);
        assert_eq!(wins[0][1], 2);
        assert_eq!(wins[2][0], 1);
        assert_eq!(wins[1][2], 1);
        assert_eq!(wins[1][0], 0);
    }

    #[test]
    fn encode_partial_rankings_unions_items_and_keeps_subsets() {
        let (items, encoded) =
            encode_partial_rankings(&rows(&[&["b", "a"], &["c"], &["a", "d"]]), "test").unwrap();
        assert_eq!(items, ["a", "b", "c", "d"]);
        assert_eq!(encoded, [vec![1, 0], vec![2], vec![0, 3]]);
    }

    #[test]
    fn encode_partial_rankings_rejects_empty_and_duplicate_rows() {
        assert_eq!(
            encode_partial_rankings(&rows(&[&["a", "b"], &[]]), "test"),
            Err("each ranking must contain at least one item".to_string())
        );
        assert_eq!(
            encode_partial_rankings(&rows(&[&["a", "a", "b"]]), "test"),
            Err("rankings must not contain duplicate items".to_string())
        );
        assert_eq!(
            encode_partial_rankings(&rows(&[&["a"], &["a"]]), "test"),
            Err("test supports at least 2 items".to_string())
        );
    }
}
