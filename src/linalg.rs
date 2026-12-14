use crate::constants::EPS;

const DIMENSION_MISMATCH: &str = "matrix and vector dimensions do not match";
const FINITE_MATRIX: &str = "matrix and vector must contain finite numbers";
const SINGULAR_MATRIX: &str = "singular matrix";

type Matrix = Vec<Vec<f64>>;

/// LU factors with partial pivoting, reusable for multiple right-hand sides.
struct Lu {
    factors: Matrix,
    swaps: Vec<usize>,
}

impl Lu {
    fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        let n = self.factors.len();
        if b.len() != n {
            return Err(DIMENSION_MISMATCH.to_string());
        }
        if b.iter().any(|value| !value.is_finite()) {
            return Err(FINITE_MATRIX.to_string());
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

fn lu_decompose(mut a: Matrix) -> Result<Lu, String> {
    let n = a.len();
    if a.iter().any(|row| row.len() != n) {
        return Err(DIMENSION_MISMATCH.to_string());
    }
    if a.iter().flatten().any(|value| !value.is_finite()) {
        return Err(FINITE_MATRIX.to_string());
    }

    let mut swaps = Vec::with_capacity(n);
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < EPS {
            return Err(SINGULAR_MATRIX.to_string());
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

pub(crate) fn solve(mut a: Vec<Vec<f64>>, b: &[f64], ridge: f64) -> Result<Vec<f64>, String> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return Err(DIMENSION_MISMATCH.to_string());
    }
    for (index, row) in a.iter_mut().enumerate() {
        row[index] += ridge;
    }
    lu_decompose(a)?.solve(b)
}

/// Diagonal of the inverse of a small dense matrix, from one factorization.
pub(crate) fn inverse_diag(a: &[Vec<f64>], ridge: f64) -> Result<Vec<f64>, String> {
    let n = a.len();
    let mut ridged = a.to_vec();
    for (index, row) in ridged.iter_mut().enumerate() {
        row[index] += ridge;
    }
    let lu = lu_decompose(ridged)?;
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
