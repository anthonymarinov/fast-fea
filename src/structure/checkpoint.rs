//! A recovery directory has a small catalog and one independently replaceable
//! checkpoint per history. The source directory is always read-only on resume.
use super::{read, Case, Suite};
use anyhow::{ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

const FORMAT: u32 = 1;
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Serialize, Deserialize)]
struct Entry {
    index: usize,
    input_sha256: String,
    max_iterations: u32,
    max_cutbacks: u32,
}

#[derive(Serialize, Deserialize)]
struct Catalog {
    format: u32,
    version: String,
    model_sha256: String,
    every: usize,
    histories: BTreeMap<String, Entry>,
}

pub struct Recovery {
    catalog: Catalog,
    source: Option<(PathBuf, Catalog)>,
}

fn atomic(path: &Path, bytes: &[u8], trailer: &[u8]) -> Result<()> {
    let scratch = path.with_extension("partial-checkpoint");
    let mut f = File::create(&scratch)?;
    f.write_all(bytes)?;
    f.write_all(trailer)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&scratch, path)?;
    #[cfg(unix)]
    File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}

impl Recovery {
    pub fn new(
        model_bytes: &[u8],
        suite: &Suite,
        every: Option<usize>,
        source: Option<&Path>,
    ) -> Result<Option<Self>> {
        if every.is_none() && source.is_none() {
            return Ok(None);
        }
        let source = source
            .map(|path| -> Result<_> {
                Ok((
                    path.to_owned(),
                    read::<Catalog>(&path.join("restart.json"))?,
                ))
            })
            .transpose()?;
        let every = every
            .or_else(|| source.as_ref().map(|(_, old)| old.every))
            .unwrap();
        ensure!(every > 0, "--checkpoint-every must be positive");
        let mut catalog = Catalog {
            format: FORMAT,
            version: VERSION.into(),
            model_sha256: format!("{:x}", Sha256::digest(model_bytes)),
            every,
            histories: BTreeMap::new(),
        };
        for (index, case) in suite.cases.iter().enumerate() {
            if let Case::History { id, input } = case {
                // Only the retry limits are excluded from the serialized physics.
                let entry = Entry {
                    index,
                    input_sha256: format!("{:x}", Sha256::digest(serde_json::to_vec(input)?)),
                    max_iterations: input.max_iterations,
                    max_cutbacks: input.max_cutbacks,
                };
                catalog.histories.insert(id.clone(), entry);
            }
        }
        ensure!(
            !catalog.histories.is_empty(),
            "checkpointing requires a history case"
        );
        if let Some((_, old)) = &source {
            ensure!(
                old.format == FORMAT && old.version == VERSION,
                "incompatible checkpoint version"
            );
            ensure!(
                catalog.model_sha256 == old.model_sha256,
                "checkpoint model mismatch"
            );
            ensure!(
                catalog.histories.keys().eq(old.histories.keys()),
                "checkpoint case ID mismatch"
            );
            for (id, current) in &catalog.histories {
                let prev = &old.histories[id];
                ensure!(
                    current.input_sha256 == prev.input_sha256,
                    "checkpoint analysis or record mismatch for {id}"
                );
                ensure!(
                    current.max_iterations >= prev.max_iterations
                        && current.max_cutbacks >= prev.max_cutbacks,
                    "restart limits may only increase for {id}"
                );
            }
        }
        Ok(Some(Self { catalog, source }))
    }

    pub fn publish(&self, out: &Path) -> Result<()> {
        atomic(
            &out.join("restart.json"),
            &serde_json::to_vec_pretty(&self.catalog)?,
            &[],
        )
    }

    pub fn case(&self, id: &str, out: &Path) -> Option<Checkpoint> {
        let entry = self.catalog.histories.get(id)?;
        let file = |i| format!("case-{i:04}.checkpoint");
        let key = serde_json::to_vec(&(
            FORMAT,
            VERSION,
            &self.catalog.model_sha256,
            id,
            &entry.input_sha256,
        ))
        .unwrap();
        Some(Checkpoint {
            path: out.join(file(entry.index)),
            source: self
                .source
                .as_ref()
                .map(|(dir, c)| dir.join(file(c.histories[id].index))),
            every: self.catalog.every,
            key,
        })
    }
}

pub struct Checkpoint {
    path: PathBuf,
    source: Option<PathBuf>,
    pub every: usize,
    key: Vec<u8>,
}

impl Checkpoint {
    fn digest(&self, data: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(&self.key)
            .chain_update(data)
            .finalize()
            .into()
    }

    pub fn save(&self, data: &impl Serialize) -> Result<()> {
        let bytes = serde_json::to_vec(data)?;
        atomic(&self.path, &bytes, &self.digest(&bytes))
            .with_context(|| format!("write checkpoint {}", self.path.display()))
    }

    pub fn load<T: DeserializeOwned>(&self) -> Result<Option<T>> {
        let Some(path) = &self.source else {
            return Ok(None);
        };
        // A worker may never have started before the interruption.
        if !path.try_exists()? {
            return Ok(None);
        }
        let bytes =
            fs::read(path).with_context(|| format!("read checkpoint {}", path.display()))?;
        ensure!(bytes.len() > 32, "truncated checkpoint");
        let (data, sum) = bytes.split_at(bytes.len() - 32);
        ensure!(self.digest(data) == sum, "checkpoint checksum mismatch");
        Ok(Some(
            serde_json::from_slice(data).context("invalid checkpoint payload")?,
        ))
    }
}
