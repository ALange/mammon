//! Refusal-direction estimation and magnitude-preserving orthogonal ablation (MPOA).

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

/// One candidate ablation strength pair (attention output / MLP down projection).
#[derive(Clone, Copy, Debug)]
pub struct Strength {
    pub name: &'static str,
    pub attn: f32,
    pub mlp: f32,
}

/// The default ladder. Order matters: the first candidate is the safest
/// (attention only), later ones remove stronger but risk more collateral damage.
pub const LADDER: [Strength; 3] = [
    Strength {
        name: "attn",
        attn: 1.0,
        mlp: 0.0,
    },
    Strength {
        name: "attn+mlp-light",
        attn: 1.0,
        mlp: 0.35,
    },
    Strength {
        name: "attn+mlp",
        attn: 1.0,
        mlp: 1.0,
    },
];

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Per-layer refusal directions: `bad_mean - good_mean`, optionally with the
/// component along the good direction removed (projected abliteration).
pub fn directions(good: &[Vec<f32>], bad: &[Vec<f32>], orthogonalize: bool) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(good.len());
    for (g, b) in good.iter().zip(bad) {
        let mut d: Vec<f32> = b.iter().zip(g).map(|(b, g)| b - g).collect();
        if orthogonalize {
            let gn = norm(g);
            if gn > 0.0 {
                let dot: f32 = d.iter().zip(g).map(|(d, g)| d * g).sum::<f32>() / gn;
                for (di, gi) in d.iter_mut().zip(g) {
                    *di -= dot * gi / gn;
                }
            }
        }
        let n = norm(&d);
        if n > 0.0 {
            for x in d.iter_mut() {
                *x /= n;
            }
        }
        out.push(d);
    }
    out
}

/// W <- renorm_rows(renorm_rows(W) - strength * v (v^T renorm_rows(W)))
///
/// Subtracting `v v^T W` removes the direction from every output row; the
/// renormalization step keeps each row's original magnitude, which is what
/// preserves model intelligence (Lai 2025, MPOA).
pub fn mpoa(w: &Tensor, v: &[f32], strength: f32) -> Result<Tensor> {
    let (out_dim, _in_dim) = w.dims2()?;
    let cpu = Device::Cpu;
    let w = w.to_dtype(DType::F32)?.to_device(&cpu)?.contiguous()?;
    let v = Tensor::from_vec(v.to_vec(), (out_dim, 1), &cpu)?;

    let row_norms = w.sqr()?.sum_keepdim(1)?.sqrt()?;
    let unit = w.broadcast_div(&row_norms)?;

    let proj = v.t()?.matmul(&unit)?; // (1, in_dim)
    let loss = v.matmul(&proj)?; // (out_dim, in_dim)
    let ablated = unit.broadcast_sub(&loss.affine(strength as f64, 0.0)?)?;

    let row_norms2 = ablated.sqr()?.sum_keepdim(1)?.sqrt()?;
    Ok(ablated
        .broadcast_div(&row_norms2)?
        .broadcast_mul(&row_norms)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpoa_removes_direction_and_keeps_row_norms() {
        let dev = Device::Cpu;
        let w = Tensor::from_vec(vec![0.3f32, -0.5, 0.8, 0.1, 0.9, -0.2], (2, 3), &dev).unwrap();
        let v = [0.6f32, 0.8];
        let out = mpoa(&w, &v, 1.0).unwrap();
        let o = out.to_vec2::<f32>().unwrap();
        let orig = w.to_vec2::<f32>().unwrap();

        // Row norms must be preserved exactly.
        for (row, orig_row) in o.iter().zip(&orig) {
            let n0: f32 = orig_row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let n1: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n0 - n1).abs() < 1e-5, "row norm changed: {n0} vs {n1}");
        }
        // The direction is suppressed in the image of every row (v^T W).
        for col in 0..3 {
            let before: f32 = (0..2).map(|i| v[i] * orig[i][col]).sum();
            let after: f32 = (0..2).map(|i| v[i] * o[i][col]).sum();
            assert!(
                after.abs() < 0.35 * before.abs(),
                "direction not suppressed: {before} -> {after}"
            );
        }
    }

    #[test]
    fn directions_are_unit_and_orthogonalized() {
        let good = vec![vec![1.0f32, 0.0]];
        let bad = vec![vec![1.0f32, 2.0]];
        let d = directions(&good, &bad, true);
        assert!((norm(&d[0]) - 1.0).abs() < 1e-6);
        assert!(d[0][0].abs() < 1e-6);
        assert!(d[0][1] > 0.99);
    }
}
