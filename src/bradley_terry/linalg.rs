pub type Matrix = Vec<Vec<f64>>;

/// LU factors with partial pivoting, reusable for multiple right-hand sides.
pub struct Lu {
    factors: Matrix,
    swaps: Vec<usize>,
}

impl Lu {
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        let n = self.factors.len();
        if b.len() != n {
            return Err("matrix and vector dimensions do not match".to_string());
        }
        if b.iter().any(|value| !value.is_finite()) {
            return Err("matrix and vector must contain finite numbers".to_string());
        }

        let mut x = b.to_vec();
        for (row, &pivot) in self.swaps.iter().enumerate() {
            x.swap(row, pivot);
        }
        for row in 0..n {
            for col in 0..row {
                x[row] -= self.factors[row][col] * x[col];
            }
        }
        for row in (0..n).rev() {
            let mut value = x[row];
            for (&factor, &x_value) in self.factors[row].iter().zip(&x).skip(row + 1) {
                value -= factor * x_value;
            }
            x[row] = value / self.factors[row][row];
        }
        Ok(x)
    }
}

pub fn lu_decompose(mut a: Matrix) -> Result<Lu, String> {
    let n = a.len();
    if a.iter().any(|row| row.len() != n) {
        return Err("matrix and vector dimensions do not match".to_string());
    }
    if a.iter().flatten().any(|value| !value.is_finite()) {
        return Err("matrix and vector must contain finite numbers".to_string());
    }

    let mut swaps = Vec::with_capacity(n);
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-12 {
            return Err("singular matrix".to_string());
        }
        swaps.push(pivot);
        a.swap(col, pivot);

        let diagonal = a[col][col];
        for row in col + 1..n {
            let factor = a[row][col] / diagonal;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = factor;
            let (above, at_row) = a.split_at_mut(row);
            let target = &mut at_row[0];
            let source = &above[col];
            for (offset, value) in target[col + 1..].iter_mut().enumerate() {
                *value -= factor * source[col + 1 + offset];
            }
        }
    }
    Ok(Lu { factors: a, swaps })
}

pub fn solve(mut a: Matrix, b: &[f64], ridge: f64) -> Result<Vec<f64>, String> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return Err("matrix and vector dimensions do not match".to_string());
    }
    for (index, row) in a.iter_mut().enumerate() {
        row[index] += ridge;
    }
    lu_decompose(a)?.solve(b)
}

/// Diagonal of the inverse of a small dense matrix, from one factorization.
pub fn inverse_diag(a: &Matrix) -> Result<Vec<f64>, String> {
    let n = a.len();
    let lu = lu_decompose(a.clone())?;
    let mut unit = vec![0.0; n];
    let mut result = Vec::with_capacity(n);
    for col in 0..n {
        unit.fill(0.0);
        unit[col] = 1.0;
        let solution = lu.solve(&unit)?;
        result.push(solution[col]);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_round_trip() {
        let a = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let x = solve(a.clone(), &[1.0, 2.0], 0.0).unwrap();
        assert!((a[0][0] * x[0] + a[0][1] * x[1] - 1.0).abs() < 1e-10);
        assert!((a[1][0] * x[0] + a[1][1] * x[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn inverse_diagonal_matches_analytic_value() {
        let a = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let diagonal = inverse_diag(&a).unwrap();
        assert!((diagonal[0] - 3.0 / 11.0).abs() < 1e-10);
        assert!((diagonal[1] - 4.0 / 11.0).abs() < 1e-10);
    }
}
