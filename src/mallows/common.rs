use std::collections::HashMap;

pub const MAX_EXACT_ITEMS: usize = 18;
pub const MIN_EXACT_ITEMS: usize = 2;

pub fn validate_ranking(ranking: &[String], items: &HashMap<&str, usize>) -> Result<(), String> {
    if ranking.len() != items.len() {
        return Err("each ranking must contain the same items".to_string());
    }
    let mut seen = vec![false; items.len()];
    for item in ranking {
        let position = items
            .get(item.as_str())
            .ok_or_else(|| "each ranking must contain the same items".to_string())?;
        if seen[*position] {
            return Err("rankings must not contain duplicate items".to_string());
        }
        seen[*position] = true;
    }

    Ok(())
}

pub fn log_partition(phi: f64, n_items: usize) -> f64 {
    (1..=n_items)
        .map(|length| {
            let mut power = 1.0;
            let mut sum = 1.0;
            for _ in 1..length {
                power *= phi;
                sum += power;
            }

            sum.ln()
        })
        .sum()
}
