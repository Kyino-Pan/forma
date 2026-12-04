//! Lossless node-level editing for self-contained glTF scenes. Geometry is decoded on demand.
mod cap;
mod decode;
mod document;
mod edit;
mod encode;
mod preview;

use document::{number, Document, Result};
use forma_core::{boolean::BoolOp, ops::subsurf_catmull_clark};
use std::fs;
use std::path::Path;

pub const HELP: &str = "forma scene INPUT.glb [--check] [--node NAME|#INDEX] [--move X,Y,Z]
            [--subdivide 1|2 | --cut TOOL.forma | --union TOOL.forma | --intersect TOOL.forma]
            [--out OUTPUT.glb] [--render preview.png] [--size PIXELS]
Lists scene nodes and triangle counts. Select a node (or a parent of one mesh) for edits.
Move uses parent-space Forma Z-up axes; cutters use mesh-local Forma Z-up coordinates.
Use --check to decode geometry. Output retains scene nodes, texture images and material bindings.";

enum Edit {
    Subdivision(usize),
    Boolean(BoolOp, String),
}

pub fn run(args: &[String]) -> Result<()> {
    if args == ["--help"] || args == ["-h"] {
        println!("{HELP}");
        return Ok(());
    }
    let mut args = args.iter();
    let path = Path::new(args.next().ok_or(HELP)?);
    let (mut node, mut movement, mut edit, mut out) = (None, None, None, None);
    let mut check = false;
    let mut render = None;
    let mut size = 512;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--check" => check = true,
            "--render" => render = Some(Path::new(args.next().ok_or("missing PNG path")?)),
            "--size" => {
                size = args
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|v| (1..=4096).contains(v))
                    .ok_or("preview size must be 1..4096")?
            }
            "--node" => node = Some(args.next().ok_or("missing node")?.as_str()),
            "--move" => {
                let nums = args
                    .next()
                    .ok_or("missing X,Y,Z")?
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| "invalid translation")?;
                let xyz: [f64; 3] = nums.try_into().map_err(|_| "expected X,Y,Z")?;
                if xyz.iter().any(|v| !v.is_finite()) {
                    return Err("invalid translation".into());
                }
                movement = Some(xyz);
            }
            "--out" => out = Some(Path::new(args.next().ok_or("missing output path")?)),
            "--subdivide" | "--cut" | "--union" | "--intersect" => {
                if edit.is_some() {
                    return Err("use one mesh operation per invocation".into());
                }
                let arg = args.next().ok_or("missing operation argument")?;
                edit = Some(match flag.as_str() {
                    "--subdivide" => Edit::Subdivision(
                        arg.parse::<usize>()
                            .ok()
                            .filter(|v| (1..=2).contains(v))
                            .ok_or("supported subdivision levels: 1, 2")?,
                    ),
                    _ => Edit::Boolean(
                        match flag.as_str() {
                            "--cut" => BoolOp::Difference,
                            "--union" => BoolOp::Union,
                            _ => BoolOp::Intersect,
                        },
                        arg.clone(),
                    ),
                });
            }
            _ => return Err(format!("unknown scene option {flag}")),
        }
    }
    if (edit.is_some() || movement.is_some()) && (node.is_none() || out.is_none()) {
        return Err("an edit requires --node and --out".into());
    }
    if out.is_some_and(|p| !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb"))) {
        return Err("--out requires a .glb path".into());
    }
    if render.is_some_and(|p| !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))) {
        return Err("--render requires a .png path".into());
    }
    let mut doc = Document::open(path)?;
    let selected = node.map(|s| doc.select(s)).transpose()?;
    if let Some(node) = selected {
        if let Some(delta) = movement {
            doc.translate(node, delta)?;
        }
        if let Some(operation) = edit {
            let n = doc.mesh_node(node)?;
            let (_, prim) = doc.editable_primitive(n)?;
            let surface = doc.surface(&prim)?;
            let subdivided = matches!(operation, Edit::Subdivision(_));
            let mesh = match operation {
                Edit::Subdivision(level) => {
                    let quads = surface
                        .mesh
                        .faces
                        .len()
                        .saturating_mul(3)
                        .saturating_mul(4usize.pow((level - 1) as u32));
                    if quads > 2_000_000 {
                        return Err("subdivision exceeds 2 million output quads".into());
                    }
                    subsurf_catmull_clark(&surface.mesh, level, 1)
                }
                Edit::Boolean(op, path) => {
                    let src = fs::read_to_string(path).map_err(|e| e.to_string())?;
                    edit::boolean(&surface, &edit::cutter(&src)?, op)?
                }
            };
            println!(
                "edit: {} faces -> {} faces",
                surface.mesh.faces.len(),
                mesh.faces.len()
            );
            if mesh.faces.is_empty() {
                doc.root["nodes"][n]
                    .as_object_mut()
                    .ok_or("invalid node")?
                    .remove("mesh");
            } else {
                doc.replace_surface(n, &surface, &mesh, subdivided)?;
            }
        }
    }
    let mut triangles = 0usize;
    for (i, n) in doc.nodes()?.iter().enumerate() {
        let name = n["name"].as_str().unwrap_or("");
        let Some(mi) = n["mesh"].as_u64() else {
            println!("#{i} {name}");
            continue;
        };
        let mut count = 0;
        for p in doc.root["meshes"][mi as usize]["primitives"]
            .as_array()
            .ok_or("invalid mesh primitives")?
        {
            if p["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let acc = p
                .get("indices")
                .unwrap_or(&p["attributes"]["POSITION"])
                .as_u64()
                .ok_or("invalid accessor")?;
            let elements = number(&doc.root["accessors"][acc as usize], "count")?;
            if elements % 3 != 0 {
                return Err("invalid triangle element count".into());
            }
            count += elements / 3;
            if check {
                doc.check_primitive(p)?;
            }
        }
        triangles += count;
        println!("#{i} {name}: {count} triangles");
    }
    println!("{} nodes, {triangles} triangles", doc.nodes()?.len());
    if let Some(path) = render {
        doc.preview(path, size)?;
    }
    if let Some(path) = out {
        doc.write(path)?;
    }
    Ok(())
}

impl Document {
    fn check_primitive(&self, p: &serde_json::Value) -> Result<()> {
        let attrs = &p["attributes"];
        let positions = self.accessor(&attrs["POSITION"], "VEC3")?;
        for i in 0..positions.count {
            positions.vector::<3>(i)?;
        }
        for (k, kind) in [("NORMAL", "VEC3"), ("TEXCOORD_0", "VEC2")] {
            if let Some(id) = attrs.get(k) {
                let a = self.accessor(id, kind)?;
                if a.count != positions.count {
                    return Err("attribute count mismatch".into());
                }
                for i in 0..a.count {
                    if k == "NORMAL" {
                        a.vector::<3>(i)?;
                    } else {
                        a.vector::<2>(i)?;
                    }
                }
            }
        }
        if let Some(id) = p.get("indices") {
            let ix = self.accessor(id, "SCALAR")?;
            for i in 0..ix.count {
                if ix.index(i)? >= positions.count {
                    return Err("mesh index out of range".into());
                }
            }
        }
        Ok(())
    }
}
