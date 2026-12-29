//! Prescribed-rotation column replay. Measured moments stay in the independent
//! scorer. See benchmarks/seismic/AXIAL.md for the fixed evaluation protocol.
use anyhow::{ensure, Context, Result};
use mechanics::structure::{Bilinear, Deterioration, SpringState, WideFlange};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Test {
    depth_m: f64,
    flange_width_m: f64,
    flange_thickness_m: f64,
    web_thickness_m: f64,
    flange_yield_pa: f64,
    web_yield_pa: f64,
    compression_n: f64,
    e_pa: f64,
    g_pa: f64,
    shear_span_m: f64,
    rotations: Vec<f64>,
}

fn predict(case: Test) -> Result<serde_json::Value> {
    let shape = WideFlange {
        depth_m: case.depth_m,
        flange_width_m: case.flange_width_m,
        flange_thickness_m: case.flange_thickness_m,
        web_thickness_m: case.web_thickness_m,
        flange_yield_pa: case.flange_yield_pa,
        web_yield_pa: case.web_yield_pa,
    };
    let pure = shape.plastic_moment(0.).context("invalid section")?;
    let loaded = shape
        .plastic_moment(case.compression_n)
        .context("invalid compression")?;
    let d = shape.depth_m;
    let b = shape.flange_width_m;
    let h = d - 2. * shape.flange_thickness_m;
    let area = h * shape.web_thickness_m;
    let i = (b * d.powi(3) - (b - shape.web_thickness_m) * h.powi(3)) / 12.;
    let l = case.shear_span_m;
    ensure!(
        l > 0. && case.e_pa > 0. && case.g_pa > 0. && case.rotations.len() >= 2,
        "invalid specimen"
    );
    let k = 1. / (l / (3. * case.e_pa * i) + 1. / (case.g_pa * area * l));
    let loss = Deterioration {
        onset_rad: 0.,
        capacity_rad: 0.27,
        residual_fraction: 0.28,
    };
    let mut predictions = Vec::new();
    for degrade in [false, true] {
        for yield_moment in [pure, loaded] {
            let law = Bilinear {
                k,
                yield_moment,
                b: 0.02,
            };
            ensure!(law.valid(), "invalid spring");
            let mut state = SpringState::default();
            let mut predicted = Vec::with_capacity(case.rotations.len());
            for &x in &case.rotations {
                let t = if degrade {
                    loss.trial(law, state, x)
                } else {
                    law.trial(state, x)
                };
                ensure!(
                    t.moment.is_finite()
                        && t.state.dissipated.is_finite()
                        && t.state.dissipated >= state.dissipated,
                    "invalid response"
                );
                predicted.push(t.moment);
                state = t.state;
            }
            predictions.push(predicted);
        }
    }
    Ok(json!({"k":k,"pure":pure,"loaded":loaded,"predictions":predictions}))
}

fn main() -> Result<()> {
    for line in io::stdin().lock().lines() {
        let test: Test = serde_json::from_str(&line?)?;
        println!("{}", predict(test)?);
    }
    Ok(())
}
