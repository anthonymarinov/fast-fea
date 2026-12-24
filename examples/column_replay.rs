//! Replay measured column rotation through the same spring law used in frame
//! histories. See benchmarks/seismic/SHAKE_TABLE.md for scope and provenance.
use anyhow::{ensure, Context, Result};
use mechanics::structure::{Bilinear, SpringState};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const SPECIMENS: [(&str, &str); 3] = [
    (
        "A3",
        "6fe33527c4d1161a22e7b688020127154b63d95b7deaeb8e09150e753fcdf736",
    ),
    (
        "B3",
        "93d1c1d4b0a0eb1a443f4e3a70dd7402de5f987106de073671f6a785af2f5323",
    ),
    (
        "C3",
        "2526337df85c9779aad239eba174a94902f6b967a4f1a25a2790d34f6a712e70",
    ),
];

fn samples(text: &str) -> Result<Vec<[f64; 2]>> {
    let mut rows = text.lines();
    ensure!(
        rows.next() == Some("Rotation\tBase moment [kN.m]\tAxial Disp. [mm]"),
        "wrong instruments"
    );
    let mut data = Vec::new();
    for row in rows {
        let fields = row
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            fields.len() == 3 && fields.iter().all(|x| x.is_finite()),
            "invalid measurement"
        );
        data.push([fields[0], fields[1] * 1000.]);
    }
    let [theta0, m0] = *data.first().context("empty record")?;
    for [theta, m] in &mut data {
        *theta -= theta0;
        *m -= m0;
    }
    Ok(data)
}

fn fit(prefix: &[[f64; 2]]) -> Result<Bilinear> {
    // Slope through the origin on the first small excursion. Use a fixed
    // hardening ratio and use the prefix peak moment as the yield estimate.
    let (mut xx, mut xy) = (0., 0.);
    for &[rotation, moment] in prefix.iter().take_while(|x| x[0].abs() < 0.003) {
        xx += rotation * rotation;
        xy += rotation * moment;
    }
    let k = xy / xx;
    let peak = prefix.iter().map(|p| p[1].abs()).fold(0., f64::max);
    let law = Bilinear {
        k,
        yield_moment: peak,
        b: 0.02,
    };
    ensure!(law.valid(), "invalid small-excursion fit");
    Ok(law)
}

fn replay(data: &[[f64; 2]]) -> Result<Value> {
    let split = data
        .iter()
        .position(|p| p[0].abs() >= 0.015)
        .context("no large excursion")?
        + 1;
    ensure!(split < data.len(), "no evaluation segment");
    let law = fit(&data[..split])?;
    let mut state = SpringState::default();
    let (mut error, mut scale) = (0., 0.);
    let (mut measured, mut predicted) = (0_f64, 0_f64);
    let (mut actual_work, mut model_work) = (0., 0.);
    let mut last = [0.; 3];
    // Run the whole measured path, including the prefix, exactly once.
    // Only score later samples. Work includes the interval across the split.
    for (i, &[theta, m]) in data.iter().enumerate() {
        let t = law.trial(state, theta);
        ensure!(
            t.moment.is_finite() && t.state.dissipated >= state.dissipated,
            "invalid spring state"
        );
        state = t.state;
        if i >= split {
            error += (t.moment - m).powi(2);
            scale += m * m;
            measured = measured.max(m.abs());
            predicted = predicted.max(t.moment.abs());
            actual_work += 0.5 * (theta - last[0]) * (m + last[1]);
            model_work += 0.5 * (theta - last[0]) * (t.moment + last[2]);
        }
        last = [theta, m, t.moment];
    }
    ensure!(scale > 0. && error.is_finite(), "empty moment response");
    Ok(
        json!({"prefix_samples":split,"scored_samples":data.len()-split,
        "k_nm_per_rad":law.k,"yield_moment_nm":law.yield_moment,"b":law.b,
        "relative_l2":(error/scale).sqrt(),"measured_peak_nm":measured,"predicted_peak_nm":predicted,
        "measured_work_j":actual_work,"predicted_work_j":model_work}),
    )
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("expected folder with A3, B3, C3")?,
    );
    let mut results = Vec::new();
    for (specimen, sha) in SPECIMENS {
        let bytes = std::fs::read(root.join(format!("{specimen}.txt")))?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == sha,
            "wrong file for {specimen}"
        );
        let data = samples(std::str::from_utf8(&bytes)?)?;
        results.push(json!({"specimen":specimen,"sha256":sha,"result":replay(&data)?}));
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_is_frozen_and_later_reversal_keeps_plastic_state() {
        let mut data = [
            [0., 0.],
            [0.001, 10.],
            [0.015, 100.],
            [0., -49.],
            [-0.015, -101.],
        ];
        let exact = replay(&data).unwrap();
        assert_eq!(exact["prefix_samples"], 3);
        assert!(exact["relative_l2"].as_f64().unwrap() < 1e-14);
        data[4][1] = -200.;
        let other = replay(&data).unwrap();
        for field in [
            "k_nm_per_rad",
            "yield_moment_nm",
            "predicted_peak_nm",
            "predicted_work_j",
        ] {
            assert_eq!(exact[field], other[field]);
        }
        assert!(other["relative_l2"].as_f64().unwrap() > 0.4);
        assert!(replay(&data[..3]).is_err());
    }
}
