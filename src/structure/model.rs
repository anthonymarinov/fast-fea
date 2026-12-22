use super::linear::{dot, scatter, Assembly, Row, System};
use super::nonlinear::{project, Effects, SpringInput};
use anyhow::{bail, ensure, Context, Result};
use mechanics::{
    structure::{action, axial, Basis, Ends, Section, Stiffness},
    AXES, V,
};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

pub type Six = [f64; 6];
pub type Nodal = BTreeMap<String, Six>;
const DOFS: [&str; 6] = ["x", "y", "z", "rx", "ry", "rz"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    version: u32,
    units: String,
    nodes: Vec<Node>,
    members: Vec<MemberInput>,
    #[serde(default)]
    constraints: Vec<Constraint>,
    #[serde(default)]
    springs: Vec<SpringInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub id: String,
    pub xyz: [f64; 3],
    #[serde(default)]
    fixed: Vec<String>,
    #[serde(default)]
    pub mass: Six,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Constraint {
    Equal {
        master: String,
        slave: String,
        dofs: Vec<String>,
    },
    Diaphragm {
        master: String,
        slaves: Vec<String>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MemberInput {
    id: String,
    nodes: [String; 2],
    section: Property,
    #[serde(default)]
    offsets: [[f64; 3]; 2],
    #[serde(default)]
    releases: [Vec<String>; 2],
    #[serde(default)]
    p_delta: bool,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Property {
    Beam {
        e: f64,
        g: f64,
        area: f64,
        iy: f64,
        iz: f64,
        j: f64,
        y: [f64; 3],
    },
    Truss {
        e: f64,
        area: f64,
    },
}

pub struct Member {
    pub id: String,
    pub nodes: [usize; 2],
    local: Stiffness,
    transform: Stiffness,
    geometric: Option<f64>,
}

impl Member {
    fn compile(input: MemberInput, ids: &HashMap<String, usize>, nodes: &[Node]) -> Result<Self> {
        let ends = [lookup(ids, &input.nodes[0])?, lookup(ids, &input.nodes[1])?];
        let pos = |i: usize| V(nodes[ends[i]].xyz) + V(input.offsets[i]);
        let i = pos(0);
        let j = pos(1);
        let (basis, mut local) = match input.section {
            Property::Beam {
                e,
                g,
                area,
                iy,
                iz,
                j: torsion,
                y,
            } => {
                ensure!(
                    [e, g, area, iy, iz, torsion].iter().all(|x| *x > 0.),
                    "section properties must be positive"
                );
                let b = Basis::new(i, j, V(y)).map_err(anyhow::Error::msg)?;
                let s = Section {
                    ea: e * area,
                    gj: g * torsion,
                    eiy: e * iy,
                    eiz: e * iz,
                };
                (b, s.elastic(b.length).map_err(anyhow::Error::msg)?)
            }
            Property::Truss { e, area } => {
                ensure!(!input.p_delta, "P-delta requires a beam");
                ensure!(e > 0. && area > 0., "truss properties must be positive");
                let d = j - i;
                let reference = if d.0[0].abs() < d.0[1].abs() {
                    AXES[0]
                } else {
                    AXES[1]
                };
                let b = Basis::new(i, j, reference).map_err(anyhow::Error::msg)?;
                (b, axial(b.length, e * area).map_err(anyhow::Error::msg)?)
            }
        };
        // Static condensation of released local bending rotations.
        for (end, releases) in input.releases.iter().enumerate() {
            for name in releases {
                let r = end * 6
                    + match name.as_str() {
                        "ry" => 4,
                        "rz" => 5,
                        _ => bail!("unknown release {name}"),
                    };
                let row = local[r];
                ensure!(row[r] > 0., "invalid or repeated release {name}");
                for a in 0..12 {
                    for b in 0..12 {
                        local[a][b] -= row[a] / row[r] * row[b];
                    }
                    local[a][r] = 0.;
                }
                local[r].fill(0.);
            }
        }
        // Column j is the local end motion under global unit DOF j.
        let mut transform = [[0.; 12]; 12];
        for col in 0..12 {
            let mut u = [0.; 12];
            u[col] = 1.;
            if col % 6 >= 3 {
                let end = col / 6;
                let arm = AXES[col % 3].cross(V(input.offsets[end]));
                u[6 * end..6 * end + 3].copy_from_slice(&arm.0);
            }
            for (row, v) in basis.to_local(u).into_iter().enumerate() {
                transform[row][col] = v;
            }
        }
        Ok(Self {
            id: input.id,
            nodes: ends,
            local,
            transform,
            geometric: input.p_delta.then_some(local[0][0] / basis.length),
        })
    }

    fn index(&self, dof: usize) -> usize {
        self.nodes[dof / 6] * 6 + dof % 6
    }

    fn assemble(&self, map: &[Row], a: &mut Assembly, effects: &mut Effects) {
        if let Some(stiffness) = self.geometric {
            let chord = std::array::from_fn(|d| {
                project((0..12).map(|i| {
                    (
                        &map[self.index(i)],
                        self.transform[6 + d][i] - self.transform[d][i],
                    )
                }))
            });
            effects.add_geometry(chord, stiffness, a);
        }
        for j in 0..12 {
            let column = action(&self.local, &self.transform.map(|row| row[j]));
            for i in 0..12 {
                let v = (0..12).map(|r| self.transform[r][i] * column[r]).sum();
                a.add(&map[self.index(i)], &map[self.index(j)], v, 0.);
            }
        }
    }

    fn local_actions(&self, u: &[f64]) -> Ends {
        let ends = std::array::from_fn(|i| u[self.index(i)]);
        let local = action(&self.transform, &ends);
        let mut f = action(&self.local, &local);
        if let Some(stiffness) = self.geometric {
            for d in 1..3 {
                let shear = stiffness * (local[6] - local[0]) * (local[6 + d] - local[d]);
                f[d] -= shear;
                f[6 + d] += shear;
            }
        }
        f
    }

    /// Net horizontal force exerted on the lower joint by this member.
    pub fn base_shear(&self, u: &[f64]) -> [f64; 2] {
        let f = self.local_actions(u);
        std::array::from_fn(|d| -(0..12).map(|i| self.transform[i][d] * f[i]).sum::<f64>())
    }

    fn forces(&self, u: &[f64], total: &mut [f64]) -> Ends {
        let f = self.local_actions(u);
        for (r, &force) in f.iter().enumerate() {
            for i in 0..12 {
                total[self.index(i)] += self.transform[r][i] * force;
            }
        }
        f
    }
}

/// Compiled story-cut entry. Without rigid offsets the four diagonal
/// blocks of the transformation are the same rotation. Only the three
/// lower-end translations can contribute to the two reported forces.
#[derive(Clone)]
pub(super) enum ShearMember {
    General(usize),
    Prismatic {
        start: [usize; 2],
        axes: [[f64; 3]; 3],
        axial: [f64; 2],
        bending: [[f64; 4]; 2],
        geometric: Option<f64>,
    },
}

impl ShearMember {
    pub fn new(m: &Member, index: usize) -> Self {
        let axes: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| m.transform[i][j]));
        for (i, row) in m.transform.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let expected = if i / 3 == j / 3 {
                    axes[i % 3][j % 3]
                } else {
                    0.
                };
                if v != expected {
                    return Self::General(index);
                }
            }
        }
        // The axial and two bending planes remain separate under the
        // supported rotational releases. Keep the full path for any coupling.
        const PLANES: [&[usize]; 3] = [&[0, 6], &[1, 5, 7, 11], &[2, 4, 8, 10]];
        for (i, cols) in PLANES.iter().enumerate() {
            if m.local[i]
                .iter()
                .enumerate()
                .any(|(j, &v)| v != 0. && !cols.contains(&j))
            {
                return Self::General(index);
            }
        }
        Self::Prismatic {
            start: m.nodes.map(|n| 6 * n),
            axes,
            axial: [m.local[0][0], m.local[0][6]],
            bending: std::array::from_fn(|i| {
                let d = i + 1;
                [d, 6 - d, 6 + d, 12 - d].map(|j| m.local[d][j])
            }),
            geometric: m.geometric,
        }
    }

    pub fn recover(&self, members: &[Member], u: &[f64]) -> [f64; 2] {
        match self {
            Self::General(i) => members[*i].base_shear(u),
            Self::Prismatic {
                start,
                axes,
                axial,
                bending,
                geometric,
            } => {
                let local = |end: usize, component: usize| {
                    let j = start[end] + component / 3 * 3;
                    let a = axes[component % 3];
                    a[0] * u[j] + a[1] * u[j + 1] + a[2] * u[j + 2]
                };
                let (a, b) = (local(0, 0), local(1, 0));
                let normal = axial[0] * a + axial[1] * b;
                let transverse = |d: usize| {
                    let k = bending[d - 1];
                    let (i, j) = (local(0, d), local(1, d));
                    let mut f =
                        k[0] * i + k[1] * local(0, 6 - d) + k[2] * j + k[3] * local(1, 6 - d);
                    if let Some(stiffness) = geometric {
                        f -= stiffness * (b - a) * (j - i);
                    }
                    f
                };
                let (y, z) = (transverse(1), transverse(2));
                std::array::from_fn(|d| -(axes[0][d] * normal + axes[1][d] * y + axes[2][d] * z))
            }
        }
    }
}

pub struct Model {
    pub nodes: Vec<Node>,
    pub members: Vec<Member>,
    pub ids: HashMap<String, usize>,
    pub map: Vec<Row>,
    pub system: System,
    pub effects: Effects,
    pub(super) gravity_cache: Option<std::sync::Mutex<Option<super::history::Gravity>>>,
}

pub fn lookup(ids: &HashMap<String, usize>, id: &str) -> Result<usize> {
    ids.get(id)
        .copied()
        .with_context(|| format!("unknown joint {id}"))
}

pub fn coord(name: &str) -> Result<usize> {
    DOFS.iter()
        .position(|&s| s == name)
        .with_context(|| format!("unknown DOF {name}"))
}

fn constraints(
    nodes: &[Node],
    ids: &HashMap<String, usize>,
    ties: Vec<Constraint>,
) -> Result<(Vec<Row>, Vec<String>)> {
    let n = nodes.len() * 6;
    let label = |i: usize| format!("{}.{}", nodes[i / 6].id, DOFS[i % 6]);
    let mut defs = vec![None; n];
    let mut assign = |i: usize, row: Row| -> Result<()> {
        ensure!(defs[i].is_none(), "conflicting constraint at {}", label(i));
        defs[i] = Some(row);
        Ok(())
    };
    for (i, node) in nodes.iter().enumerate() {
        for d in &node.fixed {
            assign(6 * i + coord(d)?, vec![])?;
        }
    }
    for tie in ties {
        match tie {
            Constraint::Equal {
                master,
                slave,
                dofs,
            } => {
                let (m, s) = (lookup(ids, &master)?, lookup(ids, &slave)?);
                ensure!(!dofs.is_empty(), "empty tie at {slave}");
                for d in dofs {
                    let j = coord(&d)?;
                    assign(6 * s + j, vec![(6 * m + j, 1.)])?;
                }
            }
            Constraint::Diaphragm { master, slaves } => {
                let m = lookup(ids, &master)?;
                ensure!(!slaves.is_empty(), "empty diaphragm at {master}");
                for slave in slaves {
                    let s = lookup(ids, &slave)?;
                    let [dx, dy, dz] = (V(nodes[s].xyz) - V(nodes[m].xyz)).0;
                    ensure!(
                        dz.abs() < 1e-9,
                        "diaphragm {master} and {slave} have different elevations"
                    );
                    assign(6 * s, vec![(6 * m, 1.), (6 * m + 5, -dy)])?;
                    assign(6 * s + 1, vec![(6 * m + 1, 1.), (6 * m + 5, dx)])?;
                    assign(6 * s + 5, vec![(6 * m + 5, 1.)])?;
                }
            }
        }
    }
    // Topologically expand nested ties once. Fixed coordinates map to zero.
    let mut labels = vec![];
    let mut map = vec![Row::new(); n];
    let mut waiting = vec![0; n];
    let mut dependents = vec![Vec::new(); n];
    let mut ready = VecDeque::new();
    for (i, def) in defs.iter().enumerate() {
        if let Some(row) = def {
            for &(j, w) in row {
                if w != 0. {
                    waiting[i] += 1;
                    dependents[j].push((i, w));
                }
            }
        } else {
            map[i].push((labels.len(), 1.));
            labels.push(label(i));
        }
        if waiting[i] == 0 {
            ready.push_back(i);
        }
    }
    while let Some(i) = ready.pop_front() {
        for &(j, w) in &dependents[i] {
            for p in 0..map[i].len() {
                let (eq, v) = map[i][p];
                if let Some((_, existing)) = map[j].iter_mut().find(|(k, _)| *k == eq) {
                    *existing += v * w;
                } else {
                    map[j].push((eq, v * w));
                }
            }
            waiting[j] -= 1;
            if waiting[j] == 0 {
                ready.push_back(j);
            }
        }
    }
    if let Some(i) = waiting.iter().position(|&v| v > 0) {
        bail!("cyclic constraint at {}", label(i));
    }
    Ok((map, labels))
}

impl Input {
    pub fn compile(self) -> Result<Model> {
        ensure!(
            self.version == 1 && self.units == "SI",
            "expected structural model version 1 in SI"
        );
        let mut ids = HashMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            ensure!(
                !node.id.trim().is_empty() && ids.insert(node.id.clone(), i).is_none(),
                "empty or duplicate joint ID {}",
                node.id
            );
            ensure!(
                node.mass.iter().all(|v| *v >= 0.),
                "negative mass at {}",
                node.id
            );
        }
        let (map, labels) = constraints(&self.nodes, &ids, self.constraints)?;
        let mut seen = HashSet::new();
        let mut a = Assembly::default();
        let mut effects = Effects::default();
        let mut members = vec![];
        for data in self.members {
            let id = data.id.clone();
            ensure!(
                !id.trim().is_empty() && seen.insert(id.clone()),
                "empty or duplicate member ID {id}"
            );
            let m =
                Member::compile(data, &ids, &self.nodes).with_context(|| format!("member {id}"))?;
            m.assemble(&map, &mut a, &mut effects);
            members.push(m);
        }
        for spring in self.springs {
            let id = spring.id.clone();
            ensure!(
                !id.trim().is_empty() && seen.insert(id.clone()),
                "empty or duplicate spring ID {id}"
            );
            effects.springs.push(
                spring
                    .compile(&ids, &self.nodes, &map, &mut a)
                    .with_context(|| format!("spring {id}"))?,
            );
        }
        for (i, row) in map.iter().enumerate() {
            a.add(row, row, 0., self.nodes[i / 6].mass[i % 6]);
        }
        let system = a.finish(&labels)?;
        effects.bind(&system)?;
        Ok(Model {
            nodes: self.nodes,
            members,
            ids,
            map,
            system,
            effects,
            gravity_cache: None,
        })
    }
}

impl Model {
    pub fn load(&self, loads: &Nodal) -> Result<Vec<f64>> {
        let mut p = vec![0.; self.map.len()];
        for (id, v) in loads {
            let i = lookup(&self.ids, id)?;
            p[6 * i..6 * i + 6].copy_from_slice(v);
        }
        Ok(p)
    }
    pub fn reduce(&self, p: &[f64]) -> Vec<f64> {
        let mut f = vec![0.; self.system.graph.ncols()];
        for (row, &v) in self.map.iter().zip(p) {
            scatter(row, v, &mut f);
        }
        f
    }
    pub fn expand(&self, q: &[f64]) -> Vec<f64> {
        self.map.iter().map(|r| dot(r, q)).collect()
    }
    pub fn nodal(&self, x: &[f64]) -> Result<Nodal> {
        ensure!(x.iter().all(|v| v.is_finite()), "nonfinite nodal result");
        Ok(self
            .nodes
            .iter()
            .zip(x.as_chunks::<6>().0)
            .map(|(n, v)| (n.id.clone(), *v))
            .collect())
    }

    pub fn elastic_static(&self, loads: &Nodal) -> Result<serde_json::Value> {
        let p = self.load(loads)?;
        let rhs = self.reduce(&p);
        let s = &self.system;
        let q = s.solve(&s.factor(&s.k)?, &s.k, &rhs)?;
        let u = self.expand(&q);
        let mut reaction: Vec<_> = p.iter().map(|x| -x).collect();
        let mut actions = BTreeMap::new();
        for member in &self.members {
            let f = member.forces(&u, &mut reaction);
            ensure!(
                f.iter().all(|v| v.is_finite()),
                "nonfinite actions at {}",
                member.id
            );
            actions.insert(&member.id, f);
        }
        Ok(
            serde_json::json!({"displacements":self.nodal(&u)?,"reactions":self.nodal(&reaction)?,"local_actions":actions}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn compiled_cuts_match_full_actions_on_inclined_members() {
        let nodes: [Node; 2] = serde_json::from_value(json!([
            {"id":"a","xyz":[1.,3.,-1.]},{"id":"b","xyz":[-2.,4.,6.]}
        ]))
        .unwrap();
        let ids = HashMap::from([("a".into(), 0), ("b".into(), 1)]);
        for kind in ["beam", "p_delta", "releases", "offset", "truss", "coupled"] {
            let mut input: MemberInput = serde_json::from_value(json!({
                "id":kind, "nodes":["a","b"],
                "section":{"kind":"beam","e":200e9,"g":80e9,"area":0.03,
                    "iy":0.002,"iz":0.003,"j":0.001,"y":[1.,-2.,0.]}
            }))
            .unwrap();
            input.p_delta = matches!(kind, "p_delta" | "releases" | "offset");
            match kind {
                "releases" => input.releases = [vec!["ry".into()], vec!["rz".into()]],
                "offset" => input.offsets[1] = [0.15, -0.05, 0.1],
                "truss" => {
                    input.section = Property::Truss {
                        e: 200e9,
                        area: 0.03,
                    }
                }
                _ => {}
            }
            let mut m = Member::compile(input, &ids, &nodes).unwrap();
            if kind == "coupled" {
                m.local[0][4] = 1e6;
            }
            let cut = ShearMember::new(&m, 0);
            assert_eq!(
                matches!(cut, ShearMember::General(_)),
                matches!(kind, "offset" | "coupled")
            );
            for k in 0..13 {
                let u: Ends =
                    std::array::from_fn(|i| ((i * 19 + k * 3) % 29) as f64 * 0.003 - 0.01);
                assert_eq!(
                    cut.recover(std::slice::from_ref(&m), &u),
                    m.base_shear(&u),
                    "{kind}"
                );
            }
        }
    }
}
