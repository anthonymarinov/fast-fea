use crate::solver::Backend;
use anyhow::Result;
use mechanics::{inverse, mv, Block, Grid, Material, Row, EMPTY, V, ZERO};
use rayon::prelude::*;

pub struct Cpu {
    g: Grid,
    u: Vec<V>,
    base: Vec<V>,
    force: Vec<V>,
    states: Vec<Material>,
    rows: Vec<Row>,
    inv: Vec<Block>,
    r: Vec<V>,
    z: Vec<V>,
    p: Vec<V>,
    ap: Vec<V>,
    dx: Vec<V>,
}
impl Cpu {
    pub fn new(g: Grid) -> Self {
        let zeros = || vec![ZERO; g.nodes()];
        Self {
            g,
            u: zeros(),
            base: zeros(),
            force: zeros(),
            states: vec![Material::default(); g.elements()],
            rows: vec![EMPTY; g.nodes()],
            inv: vec![[ZERO; 3]; g.nodes()],
            r: zeros(),
            z: zeros(),
            p: zeros(),
            ap: zeros(),
            dx: zeros(),
        }
    }
}
impl Backend for Cpu {
    fn lift(&mut self, s: f64) -> Result<()> {
        let g = self.g;
        self.u
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, u)| *u = *u + g.lift(i) * s);
        Ok(())
    }
    fn evaluate(&mut self, fraction: f64) -> Result<(f64, f64)> {
        let g = self.g;
        let min_j = self
            .states
            .par_iter_mut()
            .enumerate()
            .map(|(e, m)| {
                *m = g.state(e, &self.u);
                m.j
            })
            .reduce(|| f64::INFINITY, f64::min);
        let norm = self
            .force
            .par_iter_mut()
            .enumerate()
            .map(|(i, f)| {
                *f = g.assemble::<false>(i, &self.states, fraction, &mut { EMPTY });
                if g.fixed(i) {
                    0.
                } else {
                    f.dot(*f)
                }
            })
            .sum::<f64>()
            .sqrt();
        Ok((norm, min_j))
    }
    fn linearize(&mut self) -> Result<()> {
        let g = self.g;
        self.rows
            .par_iter_mut()
            .zip(&mut self.inv)
            .enumerate()
            .for_each(|(i, (row, inv))| {
                *row = EMPTY;
                g.assemble::<true>(i, &self.states, 0., row);
                *inv = inverse(row[0]);
            });
        Ok(())
    }
    fn cg_start(&mut self) -> Result<f64> {
        let g = self.g;
        Ok((
            &mut self.r,
            &mut self.p,
            &mut self.dx,
            &self.force,
            &self.inv,
        )
            .into_par_iter()
            .enumerate()
            .map(|(i, (r, p, dx, f, inv))| {
                *dx = ZERO;
                *r = if g.fixed(i) { ZERO } else { *f * -1. };
                *p = mv(*inv, *r);
                r.dot(*p)
            })
            .sum())
    }
    fn cg_apply(&mut self) -> Result<f64> {
        let g = self.g;
        Ok(self
            .ap
            .par_iter_mut()
            .enumerate()
            .map(|(i, ap)| {
                *ap = g.apply(i, &self.p, |j, m| self.rows[j][m]);
                ap.dot(self.p[i])
            })
            .sum())
    }
    fn cg_update(&mut self, alpha: f64) -> Result<f64> {
        Ok((
            &mut self.dx,
            &mut self.r,
            &mut self.z,
            &self.p,
            &self.ap,
            &self.inv,
        )
            .into_par_iter()
            .map(|(dx, r, z, p, ap, inv)| {
                *dx = *dx + *p * alpha;
                *r = *r - *ap * alpha;
                *z = mv(*inv, *r);
                r.dot(*z)
            })
            .sum())
    }
    fn cg_direction(&mut self, beta: f64) -> Result<()> {
        self.p
            .par_iter_mut()
            .zip(&self.z)
            .for_each(|(p, z)| *p = *z + *p * beta);
        Ok(())
    }
    fn save_base(&mut self) -> Result<()> {
        self.base.copy_from_slice(&self.u);
        Ok(())
    }
    fn trial(&mut self, alpha: f64) -> Result<()> {
        (&mut self.u, &self.base, &self.dx)
            .into_par_iter()
            .for_each(|(u, b, x)| *u = *b + *x * alpha);
        Ok(())
    }
    fn finish(&mut self) -> Result<(Vec<V>, Vec<V>, f64)> {
        let energy =
            self.states.par_iter().map(|m| m.energy).sum::<f64>() / self.g.elements() as f64;
        Ok((self.u.clone(), self.force.clone(), energy))
    }
}
