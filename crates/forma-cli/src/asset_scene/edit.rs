use super::document::{number, Document, Result};
use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::math::{Aabb, Vec3};
use forma_core::{PolyMesh, Scene};
use forma_lang::{eval_script, Dialect};
use serde_json::Value;
use std::collections::HashMap;

pub struct Surface {
    pub mesh: PolyMesh,
    // Source shading normals, indexed by source face then corner, in glTF coordinates.
    pub normals: Vec<[[f32; 3]; 3]>,
}

impl Document {
    pub fn surface(&self, prim: &Value) -> Result<Surface> {
        let attrs = &prim["attributes"];
        if prim["mode"].as_u64().unwrap_or(4) != 4 {
            return Err("triangle primitives required".into());
        }
        let xyz = self.accessor(&attrs["POSITION"], "VEC3")?;
        let uv = attrs
            .get("TEXCOORD_0")
            .map(|a| self.accessor(a, "VEC2"))
            .transpose()?;
        let normals = attrs
            .get("NORMAL")
            .map(|a| self.accessor(a, "VEC3"))
            .transpose()?;
        if uv.as_ref().is_some_and(|a| a.count != xyz.count)
            || normals.as_ref().is_some_and(|a| a.count != xyz.count)
        {
            return Err("attribute counts differ".into());
        }
        let mut mesh = PolyMesh::new();
        let mut weld = HashMap::new();
        let mut ids = Vec::with_capacity(xyz.count);
        for i in 0..xyz.count {
            let [x, y, z] = xyz.vector(i)?;
            let id = *weld
                .entry([x, y, z].map(|v| if v == 0. { 0 } else { v.to_bits() }))
                .or_insert_with(|| mesh.add_vert(Vec3::new(x as f64, -(z as f64), y as f64)));
            ids.push(id);
        }
        let ix = prim
            .get("indices")
            .map(|a| self.accessor(a, "SCALAR"))
            .transpose()?;
        let n = ix.as_ref().map_or(xyz.count, |a| a.count);
        if n % 3 != 0 || n / 3 > 4_000_000 {
            return Err("invalid or oversized mesh primitive".into());
        }
        let mut face_normals = Vec::new();
        for start in (0..n).step_by(3) {
            let mut orig = [0; 3];
            let mut vi = [0; 3];
            for i in 0..3 {
                orig[i] = match &ix {
                    Some(a) => a.index(start + i)?,
                    None => start + i,
                };
                vi[i] = *ids.get(orig[i]).ok_or("index outside positions")?;
            }
            if vi[0] == vi[1] || vi[0] == vi[2] || vi[1] == vi[2] {
                continue;
            }
            let fi = mesh.add_face(vi.to_vec(), 0, None);
            mesh.faces[fi].lineage = fi as u64 + 1;
            if let Some(a) = &uv {
                for i in orig {
                    mesh.faces[fi].uvs.push(a.vector(i)?);
                }
            }
            if let Some(a) = &normals {
                face_normals.push([a.vector(orig[0])?, a.vector(orig[1])?, a.vector(orig[2])?]);
            }
        }
        Ok(Surface {
            mesh,
            normals: face_normals,
        })
    }

    pub fn editable_primitive(&self, node: usize) -> Result<(usize, Value)> {
        let n = &self.root["nodes"][node];
        let mi = number(n, "mesh")?;
        let m = &self.root["meshes"][mi];
        let prims = m["primitives"]
            .as_array()
            .filter(|a| a.len() == 1)
            .ok_or("mesh editing requires one triangle primitive per mesh")?;
        let p = &prims[0];
        if n.get("skin").is_some()
            || p.get("targets").is_some()
            || p.get("extensions").is_some()
            || p["attributes"].as_object().is_none_or(|a| {
                a.keys()
                    .any(|k| !matches!(k.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0"))
            })
        {
            return Err(
                "editing skinned, morphed, or additional vertex attributes is unsupported".into(),
            );
        }
        Ok((mi, p.clone()))
    }
}

pub fn cutter(src: &str) -> Result<PolyMesh> {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).map_err(|e| e.to_string())?;
    let part = s.last_part_name().ok_or("cutter script produced no part")?;
    Ok((**s.get_part(part).map_err(|e| e.to_string())?).clone())
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

// Mesh components outside a connected cutter can be carried through without welding,
// topology repair, or changes to their original UV seams and authored normals.
pub fn boolean(surface: &Surface, tool: &PolyMesh, op: BoolOp) -> Result<PolyMesh> {
    let source = &surface.mesh;
    let mut parents: Vec<_> = (0..source.verts.len()).collect();
    for f in &source.faces {
        let first = root(&mut parents, f.verts[0]);
        for &v in &f.verts[1..] {
            let other = root(&mut parents, v);
            parents[other] = first;
        }
    }
    let bounds = tool.aabb();
    let mut affected = std::collections::HashSet::new();
    let mut angles: HashMap<usize, f64> = HashMap::new();
    // Also preserve containment semantics for a cutter entirely inside a closed shell.
    // For disconnected tools, conservatively process every shell together.
    let one_tool = forma_core::MeshInvariants::compute(tool).components == 1;
    let probe = tool.verts.first().copied().ok_or("empty cutter")?;
    for f in &source.faces {
        let shell = root(&mut parents, f.verts[0]);
        if affected.contains(&shell) {
            continue;
        }
        let [a, b, c] = [
            source.verts[f.verts[0]],
            source.verts[f.verts[1]],
            source.verts[f.verts[2]],
        ];
        let mut tri = Aabb::empty();
        for p in [a, b, c] {
            tri.include(p);
        }
        if !one_tool || tri.overlaps(&bounds, 1e-9) {
            affected.insert(shell);
            continue;
        }
        let (a, b, c) = (a - probe, b - probe, c - probe);
        let (la, lb, lc) = (a.len(), b.len(), c.len());
        *angles.entry(shell).or_default() += 2.
            * a.dot(b.cross(c))
                .atan2(la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb);
    }
    for (shell, winding) in angles {
        if winding.abs() > std::f64::consts::TAU {
            affected.insert(shell);
        }
    }
    let mut active = PolyMesh::new();
    active.verts = source.verts.clone();
    let mut keep = PolyMesh::new();
    keep.verts = source.verts.clone();
    for f in &source.faces {
        if affected.contains(&root(&mut parents, f.verts[0])) {
            active.faces.push(f.clone());
        } else if !matches!(op, BoolOp::Intersect) {
            keep.faces.push(f.clone());
        }
    }
    active.compact_unused_verts();
    keep.compact_unused_verts();
    let mut tool = tool.clone();
    for f in &mut tool.faces {
        f.lineage = 0;
    }
    let mut edited = match super::cap::single_plane(&active, &tool, op)? {
        Some(mesh) => mesh,
        None => boolean_op(&active, &tool, op, None, 1)?,
    };
    if !active.faces.is_empty() && !edited.faces.is_empty() {
        let original = forma_core::MeshInvariants::compute(&active);
        let acceptable = |mesh: &PolyMesh| {
            let result = forma_core::MeshInvariants::compute(mesh);
            result.boundary_edges <= original.boundary_edges
                && result.non_manifold_edges <= original.non_manifold_edges
                && (!original.consistent_winding || result.consistent_winding)
        };
        if !acceptable(&edited) {
            super::cap::repair(&mut edited)?;
            if !acceptable(&edited) {
                return Err("boolean introduced open or non-manifold edges".into());
            }
        }
    }
    let offset = keep.verts.len();
    keep.verts.extend(edited.verts);
    for mut f in edited.faces {
        for i in &mut f.verts {
            *i += offset;
        }
        keep.faces.push(f);
    }
    Ok(keep)
}

// Barycentric coordinates for attributes on fragments of an original triangle.
pub fn barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> [f64; 3] {
    let e = b - a;
    let f = c - a;
    let n = e.cross(f);
    let d = n.len_sq();
    if d == 0. {
        return [1., 0., 0.];
    }
    let v = (p - a).cross(f).dot(n) / d;
    let w = e.cross(p - a).dot(n) / d;
    [1. - v - w, v, w]
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::MeshInvariants;

    #[test]
    fn solid_edits_change_volume_and_keep_the_cut_surface_closed() {
        let mesh = cutter("m = box(2,2,2)").unwrap().triangulated();
        let source = Surface {
            mesh,
            normals: Vec::new(),
        };
        let half = cutter("m = box(4,4,2) | move(0,0,1)").unwrap();
        for op in [BoolOp::Difference, BoolOp::Intersect] {
            let result = boolean(&source, &half, op).unwrap();
            let inv = MeshInvariants::compute(&result);
            assert!(inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0);
            assert!((inv.volume - 4.).abs() < 1e-6);
        }
        let overlap = cutter("m = box(2,2,2) | move(1,0,0)").unwrap();
        let joined = boolean(&source, &overlap, BoolOp::Union).unwrap();
        let inv = MeshInvariants::compute(&joined);
        assert!(inv.watertight && inv.consistent_winding);
        assert!((inv.volume - 12.).abs() < 1e-6);
        let drill = cutter("m = cyl(0.25,3,segs=32)").unwrap();
        let drilled = boolean(&source, &drill, BoolOp::Difference).unwrap();
        let inv = MeshInvariants::compute(&drilled);
        assert!(inv.watertight && inv.genus == 1);
        assert!((inv.volume - (8. - drill.signed_volume().abs() * 2. / 3.)).abs() < 1e-5);
    }
}
