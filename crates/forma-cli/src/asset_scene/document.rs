use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

pub fn number(v: &Value, key: &str) -> Result<usize> {
    v[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("missing or invalid {key}"))
}

pub fn offset(v: &Value) -> Result<usize> {
    if v.get("byteOffset").is_none() {
        Ok(0)
    } else {
        number(v, "byteOffset")
    }
}

pub fn slice(bytes: &[u8], off: usize, len: usize) -> Result<&[u8]> {
    bytes
        .get(off..off.checked_add(len).ok_or("offset overflow")?)
        .ok_or_else(|| "buffer range outside data".into())
}

// Keep the prior output intact if a write runs out of space or is interrupted.
pub fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> std::io::Result<()>,
) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let (temp, file) = loop {
        let temp = dir.join(format!(
            ".forma-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    };
    let mut writer = BufWriter::new(file);
    let result = write(&mut writer).and_then(|()| writer.flush());
    drop(writer);
    let result = result.and_then(|()| std::fs::rename(&temp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result.map_err(|e| e.to_string())
}

pub struct Document {
    pub root: Value,
    pub bin: Vec<u8>,
    pub index_cache: std::cell::RefCell<Option<(usize, std::rc::Rc<Vec<u8>>)>>,
}

impl Document {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut input = BufReader::new(file);
        let mut word = || -> Result<u32> {
            let mut b = [0; 4];
            input.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        if word()? != 0x46546c67 || word()? != 2 || u64::from(word()?) != len {
            return Err("invalid GLB 2.0 container".into());
        }
        let json_len = word()? as usize;
        if word()? != 0x4e4f534a || json_len > 32 << 20 || json_len as u64 + 28 > len {
            return Err("invalid GLB JSON chunk".into());
        }
        let mut bytes = vec![0; json_len];
        input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let root: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let mut header = [0; 8];
        input.read_exact(&mut header).map_err(|e| e.to_string())?;
        let size = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        if &header[4..] != b"BIN\0" || size as u64 + json_len as u64 + 28 != len || size > 512 << 20
        {
            return Err("invalid or oversized embedded GLB BIN chunk (512 MiB maximum)".into());
        }
        let mut bin = vec![0; size];
        input.read_exact(&mut bin).map_err(|e| e.to_string())?;
        if root["asset"]["version"] != "2.0" || number(&root["buffers"][0], "byteLength")? > size {
            return Err("invalid embedded glTF buffer".into());
        }
        for field in ["buffers", "images"] {
            if root[field].as_array().is_some_and(|items| {
                items.iter().any(|v| {
                    v["uri"]
                        .as_str()
                        .is_some_and(|uri| !uri.starts_with("data:"))
                })
            }) {
                return Err(format!(
                    "external {field} require a self-contained GLB before scene export"
                ));
            }
        }
        Ok(Self {
            root,
            bin,
            index_cache: Default::default(),
        })
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut json = serde_json::to_vec(&self.root).map_err(|e| e.to_string())?;
        json.resize((json.len() + 3) & !3, b' ');
        let bin_len = (self.bin.len() + 3) & !3;
        let len = u32::try_from(28 + json.len() + bin_len).map_err(|_| "GLB exceeds 4 GiB")?;
        write_atomic(path, |out| {
            for word in [0x46546c67, 2, len, json.len() as u32, 0x4e4f534a] {
                out.write_all(&word.to_le_bytes())?;
            }
            out.write_all(&json)?;
            out.write_all(&(bin_len as u32).to_le_bytes())?;
            out.write_all(b"BIN\0")?;
            out.write_all(&self.bin)?;
            out.write_all(&[0; 3][..bin_len - self.bin.len()])?;
            Ok(())
        })
    }

    pub fn nodes(&self) -> Result<&Vec<Value>> {
        self.root["nodes"]
            .as_array()
            .ok_or_else(|| "missing nodes".into())
    }

    pub fn select(&self, name: &str) -> Result<usize> {
        let nodes = self.nodes()?;
        if let Some(id) = name.strip_prefix('#').and_then(|s| s.parse::<usize>().ok()) {
            return nodes
                .get(id)
                .map(|_| id)
                .ok_or_else(|| format!("unknown node {name}"));
        }
        let mut matches = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n["name"].as_str() == Some(name));
        let (id, _) = matches
            .next()
            .ok_or_else(|| format!("unknown node {name}"))?;
        if matches.next().is_some() {
            return Err(format!("ambiguous node {name}; use #index"));
        }
        Ok(id)
    }

    pub fn mesh_node(&self, node: usize) -> Result<usize> {
        let nodes = self.nodes()?;
        let mut pending = vec![node];
        let mut found = None;
        let mut seen = std::collections::HashSet::new();
        while let Some(i) = pending.pop() {
            if !seen.insert(i) {
                return Err("invalid repeated node in hierarchy".into());
            }
            let n = nodes.get(i).ok_or("invalid child node")?;
            if n.get("mesh").is_some() && found.replace(i).is_some() {
                return Err("select a node with a single mesh descendant".into());
            }
            if let Some(c) = n["children"].as_array() {
                for child in c {
                    pending.push(child.as_u64().ok_or("invalid node index")? as usize);
                }
            }
        }
        found.ok_or_else(|| "selected node has no mesh".into())
    }

    pub fn translate(&mut self, node: usize, xyz: [f64; 3]) -> Result<()> {
        let n = &mut self.root["nodes"][node];
        let delta = [xyz[0], xyz[2], -xyz[1]];
        if let Some(matrix) = n.get_mut("matrix") {
            let m = matrix
                .as_array_mut()
                .filter(|a| a.len() == 16)
                .ok_or("invalid matrix")?;
            for i in 0..3 {
                m[12 + i] = json!(m[12 + i].as_f64().ok_or("invalid matrix")? + delta[i]);
            }
        } else {
            let mut t = delta;
            if let Some(old) = n.get("translation") {
                for i in 0..3 {
                    t[i] += old[i].as_f64().ok_or("invalid translation")?;
                }
            }
            n["translation"] = json!(t);
        }
        Ok(())
    }
}
