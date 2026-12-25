//! Replay measured column rotation through the same spring law used in frame
//! histories. See benchmarks/seismic/SHAKE_TABLE.md for scope and provenance.
use anyhow::{ensure, Context, Result};
use mechanics::structure::{Bilinear, Deterioration, SpringState};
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

// Parameters and split fixed in benchmarks/seismic/CYCLIC.md.
const LOSS: Deterioration = Deterioration {
    onset_rad: 0.,
    capacity_rad: 0.27,
    residual_fraction: 0.28,
};
const TRANSFER: [(&str, &str); 9] = [
    (
        "C1",
        "91e28aa31c0fd56ae707c36dd46519ccf45165f17b7413d3d6831e14c749b38c",
    ),
    (
        "C2",
        "3c488e78421ca0b7f27100b922086c610c1dc3504ad5ec057f33ee9fe9bde5ed",
    ),
    (
        "C3",
        "595501c148adc8a061a4c02998dbe8e56ba33845895ac64384f896cb258fe479",
    ),
    (
        "C5",
        "d7f731a482a06a311345768b0875f59e8a70e8153349c4c76f4fc17bf4fe1b51",
    ),
    (
        "C6",
        "ce28ea7dbc343a51bb2768a37c4988ada36580bd51dd41168f4efa97c48e50dd",
    ),
    (
        "C7",
        "98e84cd1ffd7f686bb47e90812bffed3e32fc8a869b82e0f07d98cd60589b5bc",
    ),
    (
        "C8",
        "7d65df59606ba6f64484eff27f186ecdf32f07948b34eeeadd4b47122d7ef223",
    ),
    (
        "C9",
        "6d5152280e9afd9d515dfcb4b775f50c38d408ddc27e8d10d1a0007f605d441f",
    ),
    (
        "C10",
        "fd69e593dfac241573fcc15c3e9903df4dc8bf7d641a73e5cf970731a7fb0a86",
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

fn replay(data: &[[f64; 2]], loss: Option<Deterioration>, trace: bool) -> Result<Value> {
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
    let mut path = Vec::new();
    let mut last = [0.; 3];
    // Run the whole measured path, including the prefix, exactly once.
    // Only score later samples. Work includes the interval across the split.
    for (i, &[theta, m]) in data.iter().enumerate() {
        let t = match loss {
            Some(d) => d.trial(law, state, theta),
            None => law.trial(state, theta),
        };
        if trace {
            path.push([t.moment, t.state.cumulative, t.state.dissipated]);
        }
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
    let mut result = json!({"prefix_samples":split,"scored_samples":data.len()-split,
        "k_nm_per_rad":law.k,"yield_moment_nm":law.yield_moment,"b":law.b,
        "relative_l2":(error/scale).sqrt(),"measured_peak_nm":measured,"predicted_peak_nm":predicted,
        "measured_work_j":actual_work,"predicted_work_j":model_work});
    if loss.is_some() {
        result["cumulative_plastic_rad"] = json!(state.cumulative);
        result["dissipated_j"] = json!(state.dissipated);
    }
    if trace {
        result["trace"] = json!(path);
    }
    Ok(result)
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = PathBuf::from(args.next().context("expected folder with A3, B3, C3")?);
    let other = args.next().map(PathBuf::from);
    let flag = args.next();
    let trace = flag.is_some();
    ensure!(
        (flag.is_none() || flag.unwrap() == "--trace") && args.next().is_none(),
        "expected DEVELOPMENT [TRANSFER [--trace]]"
    );
    let mut results = Vec::new();
    for (program, folder, tests) in [
        ("development", Some(&root), &SPECIMENS[..]),
        ("transfer", other.as_ref(), &TRANSFER[..]),
    ] {
        let Some(folder) = folder else {
            continue;
        };
        for &(specimen, sha) in tests {
            let bytes = std::fs::read(folder.join(format!("{specimen}.txt")))?;
            ensure!(
                format!("{:x}", Sha256::digest(&bytes)) == sha,
                "wrong file for {program} {specimen}"
            );
            let data = samples(std::str::from_utf8(&bytes)?)?;
            let mut row =
                json!({"specimen":specimen,"sha256":sha,"result":replay(&data,None,trace)?});
            if other.is_some() {
                row["program"] = json!(program);
                row["deteriorating"] = replay(&data, Some(LOSS), trace)?;
            }
            if trace {
                println!("{}", serde_json::to_string(&row)?);
            } else {
                results.push(row);
            }
        }
    }
    if !trace {
        println!("{}", serde_json::to_string_pretty(&results)?);
    }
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
        let exact = replay(&data, None, false).unwrap();
        assert_eq!(exact["prefix_samples"], 3);
        assert!(exact["relative_l2"].as_f64().unwrap() < 1e-14);
        data[4][1] = -200.;
        let other = replay(&data, None, false).unwrap();
        for field in [
            "k_nm_per_rad",
            "yield_moment_nm",
            "predicted_peak_nm",
            "predicted_work_j",
        ] {
            assert_eq!(exact[field], other[field]);
        }
        assert!(other["relative_l2"].as_f64().unwrap() > 0.4);
        assert!(replay(&data[..3], None, false).is_err());
    }
}
