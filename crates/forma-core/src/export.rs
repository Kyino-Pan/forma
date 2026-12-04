//! Native exporters: Binary glTF 2.0 (.glb), Wavefront (.obj), Binary (.stl),
//! 3MF (.3mf), faceted STEP (.step/.stp), and Blender (.blend via optional Blender CLI bridge).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::units::Unit;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Compute deterministic triplanar box UV coordinates for vertex `p` on a face with normal `n`.
#[inline]
pub fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

#[inline]
fn normalize_f32_unit(n: [f32; 3], fallback: [f32; 3], yup: bool) -> [f32; 3] {
    if n[0].is_finite() && n[1].is_finite() && n[2].is_finite() {
        let l2 = (n[0] as f64) * (n[0] as f64) + (n[1] as f64) * (n[1] as f64) + (n[2] as f64) * (n[2] as f64);
        if l2 > 1e-12 {
            let inv = 1.0 / l2.sqrt();
            return [(n[0] as f64 * inv) as f32, (n[1] as f64 * inv) as f32, (n[2] as f64 * inv) as f32];
        }
    }
    if fallback[0].is_finite() && fallback[1].is_finite() && fallback[2].is_finite() {
        let l2 = (fallback[0] as f64) * (fallback[0] as f64)
            + (fallback[1] as f64) * (fallback[1] as f64)
            + (fallback[2] as f64) * (fallback[2] as f64);
        if l2 > 1e-12 {
            let inv = 1.0 / l2.sqrt();
            return [
                (fallback[0] as f64 * inv) as f32,
                (fallback[1] as f64 * inv) as f32,
                (fallback[2] as f64 * inv) as f32,
            ];
        }
    }
    if yup { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }
}

struct PackedGlbPrim {
    gid: usize,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

/// Build per-material-group compacted, unconditionally welded triangle primitives with
/// strictly unit-length normals for compact, engine-clean glTF 2.0 export.
/// Positions are scaled by `scale` (`unit.meters_per_unit()`) to glTF metres.
fn pack_glb_primitives(mesh: &PolyMesh, yup: bool, scale: f64) -> Vec<PackedGlbPrim> {
    use std::collections::HashMap;
    let pos_quant = 1e6 / scale.min(1.0).max(1e-12);
    let conv = |p: Vec3| -> [f32; 3] {
        if yup {
            [p.x as f32, p.z as f32, (-p.y) as f32]
        } else {
            p.to_f32_array()
        }
    };

    let has_mats = !mesh.materials.is_empty();
    let num_groups = if has_mats { mesh.materials.len() } else { 1 };
    let corner_normals = mesh.compute_corner_normals();

    type WeldKey = ([i64; 3], [i64; 3], [u32; 2]);
    struct GroupBuilder {
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        indices: Vec<u32>,
        bmin: [f32; 3],
        bmax: [f32; 3],
        cache: HashMap<WeldKey, u32>,
    }

    let mut groups: Vec<GroupBuilder> = (0..num_groups)
        .map(|_| GroupBuilder {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            bmin: [f32::INFINITY; 3],
            bmax: [f32::NEG_INFINITY; 3],
            cache: HashMap::new(),
        })
        .collect();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let raw_n = mesh.face_normal(fi);
        let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
        let grp = &mut groups[gid];
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let cn = &corner_normals[fi];

        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let va = mesh.verts[f.verts[ca]];
            let vb = mesh.verts[f.verts[cb]];
            let vc = mesh.verts[f.verts[cc]];
            let tri_n = (vb - va).cross(vc - va).normalized();
            let fallback_n = if tri_n.len_sq() > 1e-18 {
                conv(tri_n)
            } else {
                conv(raw_n)
            };
            let proj_n = if raw_n.len_sq() > 1e-18 {
                raw_n
            } else if tri_n.len_sq() > 1e-18 {
                tri_n
            } else {
                cn[ca]
            };

            let mut tri_idx = [0u32; 3];
            for (slot, ci) in [ca, cb, cc].into_iter().enumerate() {
                let vi = f.verts[ci];
                let v = mesh.verts[vi] * scale;
                let p = conv(v);
                let n = normalize_f32_unit(conv(cn[ci]), fallback_n, yup);
                let uv = if has_face_uvs {
                    let u = f.uvs[ci];
                    [
                        if u[0].is_finite() { u[0] } else { 0.0 },
                        if u[1].is_finite() { u[1] } else { 0.0 },
                    ]
                } else {
                    triplanar_uv(v, proj_n)
                };
                let uv_bits = |x: f32| -> u32 {
                    if x == 0.0 { 0 } else { x.to_bits() }
                };
                let key = (
                    [
                        (p[0] as f64 * pos_quant).round() as i64,
                        (p[1] as f64 * pos_quant).round() as i64,
                        (p[2] as f64 * pos_quant).round() as i64,
                    ],
                    [
                        (n[0] as f64 * 1e4).round() as i64,
                        (n[1] as f64 * 1e4).round() as i64,
                        (n[2] as f64 * 1e4).round() as i64,
                    ],
                    [uv_bits(uv[0]), uv_bits(uv[1])],
                );
                let idx = *grp.cache.entry(key).or_insert_with(|| {
                    let id = grp.positions.len() as u32;
                    for (k, &coord) in p.iter().enumerate() {
                        grp.bmin[k] = grp.bmin[k].min(coord);
                        grp.bmax[k] = grp.bmax[k].max(coord);
                    }
                    grp.positions.push(p);
                    grp.normals.push(n);
                    grp.uvs.push(uv);
                    id
                });
                tri_idx[slot] = idx;
            }
            if tri_idx[0] != tri_idx[1] && tri_idx[1] != tri_idx[2] && tri_idx[2] != tri_idx[0] {
                grp.indices.extend_from_slice(&tri_idx);
            }
        }
    }

    groups
        .into_iter()
        .enumerate()
        .filter(|(_, g)| !g.indices.is_empty() && !g.positions.is_empty())
        .map(|(gid, g)| PackedGlbPrim {
            gid,
            positions: g.positions,
            normals: g.normals,
            uvs: g.uvs,
            indices: g.indices,
            bmin: g.bmin,
            bmax: g.bmax,
        })
        .collect()
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (zero disk I/O),
/// treating model coordinates as metres.
pub fn write_glb_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    write_glb_bytes_with_unit(mesh, yup, Unit::Meter)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes. glTF positions are defined in metres,
/// so vertex positions are scaled from `unit` to metres (normals are unaffected).
pub fn write_glb_bytes_with_unit(mesh: &PolyMesh, yup: bool, unit: Unit) -> Result<Vec<u8>, String> {
    let has_mats = !mesh.materials.is_empty();
    let prims = pack_glb_primitives(mesh, yup, unit.meters_per_unit());
    if prims.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }

    let est_bytes: usize = prims
        .iter()
        .map(|p| p.positions.len() * 32 + p.indices.len() * 4 + 16)
        .sum();
    let mut bin = Vec::with_capacity(est_bytes);
    let mut bviews_json = String::new();
    let mut accs_json = String::new();
    let mut prims_json = String::new();
    let mut bv_idx = 0usize;
    let mut acc_idx = 0usize;

    for (k, p) in prims.iter().enumerate() {
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }
        let pos_off = bin.len();
        for v in &p.positions {
            bin.extend_from_slice(&v[0].to_le_bytes());
            bin.extend_from_slice(&v[1].to_le_bytes());
            bin.extend_from_slice(&v[2].to_le_bytes());
        }
        let pos_blen = p.positions.len() * 12;

        let nrm_off = bin.len();
        for n in &p.normals {
            bin.extend_from_slice(&n[0].to_le_bytes());
            bin.extend_from_slice(&n[1].to_le_bytes());
            bin.extend_from_slice(&n[2].to_le_bytes());
        }
        let nrm_blen = p.normals.len() * 12;

        let uv_off = bin.len();
        for uv in &p.uvs {
            bin.extend_from_slice(&uv[0].to_le_bytes());
            bin.extend_from_slice(&uv[1].to_le_bytes());
        }
        let uv_blen = p.uvs.len() * 8;

        let idx_off = bin.len();
        let use_u16 = p.positions.len() < u16::MAX as usize;
        let (idx_ctype, idx_blen) = if use_u16 {
            for &ix in &p.indices {
                bin.extend_from_slice(&(ix as u16).to_le_bytes());
            }
            (5123u32, p.indices.len() * 2)
        } else {
            for &ix in &p.indices {
                bin.extend_from_slice(&ix.to_le_bytes());
            }
            (5125u32, p.indices.len() * 4)
        };
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }

        if k > 0 {
            bviews_json.push(',');
            accs_json.push(',');
            prims_json.push(',');
        }
        let (pos_bv, nrm_bv, uv_bv, idx_bv) = (bv_idx, bv_idx + 1, bv_idx + 2, bv_idx + 3);
        let (pos_acc, nrm_acc, uv_acc, idx_acc) = (acc_idx, acc_idx + 1, acc_idx + 2, acc_idx + 3);
        bv_idx += 4;
        acc_idx += 4;

        bviews_json.push_str(&format!(
            r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_blen},"target":34962}},{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{nrm_blen},"target":34962}},{{"buffer":0,"byteOffset":{uv_off},"byteLength":{uv_blen},"target":34962}},{{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_blen},"target":34963}}"#
        ));
        accs_json.push_str(&format!(
            r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3"}},{{"bufferView":{uv_bv},"componentType":5126,"count":{},"type":"VEC2"}},{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
            p.positions.len(),
            p.bmin[0], p.bmin[1], p.bmin[2],
            p.bmax[0], p.bmax[1], p.bmax[2],
            p.normals.len(),
            p.uvs.len(),
            p.indices.len(),
        ));

        if has_mats {
            prims_json.push_str(&format!(
                r#"{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"TEXCOORD_0":{uv_acc}}},"indices":{idx_acc},"material":{},"mode":4}}"#,
                p.gid
            ));
        } else {
            prims_json.push_str(&format!(
                r#"{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"TEXCOORD_0":{uv_acc}}},"indices":{idx_acc},"mode":4}}"#,
            ));
        }
    }

    let mats_json = if has_mats {
        let mut s = String::from(r#","materials":["#);
        for (i, mat) in mesh.materials.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let name_json = serde_json::to_string(&mat.name).unwrap_or_else(|_| "\"mat\"".to_string());
            s.push_str(&format!(
                r#"{{"name":{},"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},{}],"metallicFactor":{},"roughnessFactor":{}}}}}"#,
                name_json,
                mat.color[0], mat.color[1], mat.color[2], mat.color[3],
                mat.metallic, mat.roughness
            ));
        }
        s.push(']');
        s
    } else {
        String::new()
    };

    let yup_flag = if yup { "true" } else { "false" };
    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"forma-core 0.4","extras":{{"forma_yup":{}}}}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"forma_mesh"}}],"meshes":[{{"name":"forma_mesh","primitives":[{}]}}]{},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        yup_flag,
        prims_json,
        mats_json,
        bin.len(),
        bviews_json,
        accs_json,
    )
    .into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB Header
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());          // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    // BIN Chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing.
/// Multiple nodes referencing the same `Arc<PolyMesh>` share a single glTF mesh buffer.
pub fn write_scene_glb_bytes(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_glb_bytes_with_unit(nodes, yup, Unit::Meter)
}

/// Multi-node glTF export with positions and node translations scaled from `unit` to metres.
pub fn write_scene_glb_bytes_with_unit(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    use std::collections::HashMap;
    let k = unit.meters_per_unit();
    if nodes.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }
    let conv = |p: Vec3| -> [f32; 3] {
        if yup { [p.x as f32, p.z as f32, (-p.y) as f32] } else { p.to_f32_array() }
    };

    let mut bin: Vec<u8> = Vec::new();
    let mut bviews: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut gltf_materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_dedup: HashMap<String, usize> = HashMap::new();
    let mut gltf_meshes: Vec<serde_json::Value> = Vec::new();
    let mut mesh_ptr_map: HashMap<usize, usize> = HashMap::new();
    let mut gltf_nodes: Vec<serde_json::Value> = Vec::new();

    for &(node_name, arc_mesh, trans) in nodes {
        let ptr = std::sync::Arc::as_ptr(arc_mesh) as usize;
        let mesh_idx = if let Some(&existing) = mesh_ptr_map.get(&ptr) {
            existing
        } else {
            let mesh = arc_mesh.as_ref();
            let has_mats = !mesh.materials.is_empty();
            let packed = pack_glb_primitives(mesh, yup, k);
            if packed.is_empty() {
                continue;
            }

            let mut prims: Vec<serde_json::Value> = Vec::with_capacity(packed.len());
            for p in &packed {
                while (bin.len() & 3) != 0 { bin.push(0); }
                let pos_off = bin.len();
                for v in &p.positions { for c in v { bin.extend_from_slice(&c.to_le_bytes()); } }
                let pos_bv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":pos_off,"byteLength":p.positions.len()*12,"target":34962}));
                let pos_acc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":pos_bv,"componentType":5126,"count":p.positions.len(),"type":"VEC3","min":p.bmin,"max":p.bmax}));

                let nrm_off = bin.len();
                for n in &p.normals { for c in n { bin.extend_from_slice(&c.to_le_bytes()); } }
                let nrm_bv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":nrm_off,"byteLength":p.normals.len()*12,"target":34962}));
                let nrm_acc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":nrm_bv,"componentType":5126,"count":p.normals.len(),"type":"VEC3"}));

                let uv_off = bin.len();
                for uv in &p.uvs { for c in uv { bin.extend_from_slice(&c.to_le_bytes()); } }
                let uv_bv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":uv_off,"byteLength":p.uvs.len()*8,"target":34962}));
                let uv_acc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":uv_bv,"componentType":5126,"count":p.uvs.len(),"type":"VEC2"}));

                let ioff = bin.len();
                let use_u16 = p.positions.len() < u16::MAX as usize;
                let (ictype, iblen) = if use_u16 {
                    for &ix in &p.indices { bin.extend_from_slice(&(ix as u16).to_le_bytes()); }
                    (5123u32, p.indices.len() * 2)
                } else {
                    for &ix in &p.indices { bin.extend_from_slice(&ix.to_le_bytes()); }
                    (5125u32, p.indices.len() * 4)
                };
                while (bin.len() & 3) != 0 { bin.push(0); }
                let ibv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":ioff,"byteLength":iblen,"target":34963}));
                let iacc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":ibv,"componentType":ictype,"count":p.indices.len(),"type":"SCALAR"}));

                let mut prim = serde_json::json!({
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                    "indices": iacc,
                    "mode": 4
                });
                if has_mats {
                    let mat = &mesh.materials[p.gid];
                    let key = format!("{}:{:?}:{}:{}", mat.name, mat.color, mat.metallic, mat.roughness);
                    let mslot = *mat_dedup.entry(key).or_insert_with(|| {
                        let idx = gltf_materials.len();
                        gltf_materials.push(serde_json::json!({
                            "name": mat.name,
                            "pbrMetallicRoughness": {
                                "baseColorFactor": mat.color,
                                "metallicFactor": mat.metallic,
                                "roughnessFactor": mat.roughness
                            }
                        }));
                        idx
                    });
                    prim["material"] = serde_json::json!(mslot);
                }
                prims.push(prim);
            }
            let mid = gltf_meshes.len();
            gltf_meshes.push(serde_json::json!({"name": node_name, "primitives": prims}));
            mesh_ptr_map.insert(ptr, mid);
            mid
        };

        let mut node_obj = serde_json::json!({"name": node_name, "mesh": mesh_idx});
        if trans[0].abs() > 1e-9 || trans[1].abs() > 1e-9 || trans[2].abs() > 1e-9 {
            let tv = conv(Vec3::new(trans[0] * k, trans[1] * k, trans[2] * k));
            node_obj["translation"] = serde_json::json!(tv);
        }
        gltf_nodes.push(node_obj);
    }

    if gltf_nodes.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }
    while bin.len() % 4 != 0 { bin.push(0); }

    let node_indices: Vec<usize> = (0..gltf_nodes.len()).collect();
    let mut root = serde_json::json!({
        "asset": {"version": "2.0", "generator": "forma-core 0.4", "extras": {"forma_yup": yup}},
        "scene": 0,
        "scenes": [{"nodes": node_indices}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "accessors": accessors,
        "bufferViews": bviews,
        "buffers": [{"byteLength": bin.len()}]
    });
    if !gltf_materials.is_empty() {
        root["materials"] = serde_json::json!(gltf_materials);
    }

    let mut json_bytes = root.to_string().into_bytes();
    while json_bytes.len() % 4 != 0 { json_bytes.push(b' '); }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with flat/smooth normals,
/// automatic triplanar or unwrapped `TEXCOORD_0` UVs, and optional per-face PBR `materials`.
/// Note: `yup = true` emits glTF 2.0 spec-compliant Y-up coordinates (`(x,y,z) -> (x,z,-y)`).
pub fn write_glb(mesh: &PolyMesh, path: &Path, yup: bool) -> Result<(), String> {
    write_glb_with_unit(mesh, path, yup, Unit::Meter)
}

/// Write a `.glb` file, scaling positions from `unit` to glTF metres.
pub fn write_glb_with_unit(mesh: &PolyMesh, path: &Path, yup: bool, unit: Unit) -> Result<(), String> {
    let bytes = write_glb_bytes_with_unit(mesh, yup, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_obj_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(mesh.verts.len() * 32 + mesh.faces.len() * 20);
    writeln!(out, "# Exported by forma-core 0.4").map_err(|e| e.to_string())?;
    for v in &mesh.verts {
        writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z).map_err(|e| e.to_string())?;
    }
    for face in &mesh.faces {
        write!(out, "f").map_err(|e| e.to_string())?;
        for &vi in &face.verts {
            write!(out, " {}", vi + 1).map_err(|e| e.to_string())?;
        }
        writeln!(out).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

pub fn write_obj(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_obj_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_stl_binary_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut tris: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3])> = Vec::new();
    for fi in 0..mesh.faces.len() {
        let n = mesh.face_normal(fi).to_f32_array();
        for [a, b, c] in mesh.triangulate_face(fi) {
            tris.push((
                n,
                mesh.verts[a].to_f32_array(),
                mesh.verts[b].to_f32_array(),
                mesh.verts[c].to_f32_array(),
            ));
        }
    }
    let mut out = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    let msg = b"forma-core 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, a, b, c) in tris {
        for v in [n, a, b, c] {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    Ok(out)
}

pub fn write_stl_binary(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_stl_binary_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to 3MF bytes, declaring model coordinates as metres.
pub fn write_3mf_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_3mf_bytes_with_unit(mesh, Unit::Meter)
}

/// Export a PolyMesh to 3MF bytes (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
/// Vertices are written in model units and `model/@unit` declares `unit`, so slicers and CAD
/// tools interpret the coordinates at the right physical size.
pub fn write_3mf_bytes_with_unit(mesh: &PolyMesh, unit: Unit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to 3MF".into());
    }
    let content_types = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>"#,
        r#"<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>"#,
        r#"</Types>"#
    );
    let rels = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>"#,
        r#"</Relationships>"#
    );
    let mut model = String::with_capacity(mesh.verts.len() * 48 + mesh.faces.len() * 40 + 512);
    model.push_str(&format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><model unit="{}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices>"#,
        unit.threemf_name()
    ));
    for v in &mesh.verts {
        model.push_str(&format!(r#"<vertex x="{:.6}" y="{:.6}" z="{:.6}"/>"#, v.x, v.y, v.z));
    }
    model.push_str("</vertices><triangles>");
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            model.push_str(&format!(r#"<triangle v1="{a}" v2="{b}" v3="{c}"/>"#));
        }
    }
    model.push_str(
        r#"</triangles></mesh></object></resources><build><item objectid="1"/></build></model>"#,
    );

    let files: [(&str, &[u8]); 3] = [
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", model.as_bytes()),
    ];

    let mut zip = Vec::with_capacity(model.len() + 1024);
    let mut central = Vec::with_capacity(256);
    for (name, data) in &files {
        let off = zip.len() as u32;
        let crc = zip_crc32(data);
        let len = data.len() as u32;
        let nb = name.as_bytes();
        // Local file header (stored, method=0)
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(nb);
    }
    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    // End of central directory
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    Ok(zip)
}

/// Export a PolyMesh to 3MF (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
pub fn write_3mf(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_3mf_with_unit(mesh, path, Unit::Meter)
}

/// Export a PolyMesh to a 3MF file declaring `unit`.
pub fn write_3mf_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let zip = write_3mf_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&zip).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn zip_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) bytes (watertight planar-face solid;
/// no analytic cylindrical/NURBS surfaces).
pub fn write_step_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_step_bytes_with_unit(mesh, Unit::Meter)
}

/// STEP `#9` LENGTH_UNIT entity (plus helper entities `#14..#17` for non-SI units such as inches).
/// Metric units use `SI_UNIT` with an SI prefix; imperial units use `CONVERSION_BASED_UNIT`
/// defined against millimetres.
fn step_length_unit_entities(unit: Unit) -> String {
    let si = |prefix: &str| format!("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({prefix},.METRE.));\n");
    let imperial = |name: &str, mm: &str| {
        format!(
            "#9=(CONVERSION_BASED_UNIT('{name}',#14)LENGTH_UNIT()NAMED_UNIT(#15));\n\
             #14=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({mm}),#16);\n\
             #15=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n\
             #16=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
        )
    };
    match unit {
        Unit::Meter => si("$"),
        Unit::Centimeter => si(".CENTI."),
        Unit::Millimeter => si(".MILLI."),
        Unit::Micrometer => si(".MICRO."),
        Unit::Inch => imperial("INCH", "25.4"),
        Unit::Foot => imperial("FOOT", "304.8"),
    }
}

/// Export a PolyMesh to faceted STEP (AP214). Coordinates are written in model units and the
/// geometric context declares `unit` as its length unit. The 1e-6 m distance accuracy is
/// converted into model units so it stays physically constant.
pub fn write_step_bytes_with_unit(mesh: &PolyMesh, unit: Unit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to STEP".into());
    }
    let mut s = String::with_capacity(mesh.verts.len() * 120 + mesh.faces.len() * 480 + 2048);
    s.push_str(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('Forma Pure-Rust Faceted Manifold Solid (Planar Faces)'),'2;1');\n\
         FILE_NAME('forma_part.step','2026-12-03T00:00:00',('forma'),('forma-core 0.4'),'forma-core','forma','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('forma_part','forma_part','',(#3));\n\
         #5=PRODUCT_DEFINITION_FORMATION('','',#4);\n\
         #6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n\
         #7=PRODUCT_DEFINITION('design','',#5,#6);\n\
         #8=PRODUCT_DEFINITION_SHAPE('','',#7);\n",
    );
    s.push_str(&step_length_unit_entities(unit));
    s.push_str(&format!(
        "#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n\
         #11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n\
         #12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({:.6E}),#9,'distance_accuracy_value','');\n\
         #13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));\n",
        1e-6 / unit.meters_per_unit()
    ));

    let mut next_id = 20usize;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // 1. Vertices -> CARTESIAN_POINT + VERTEX_POINT
    let mut vp_ids = Vec::with_capacity(mesh.verts.len());
    let mut cp_ids = Vec::with_capacity(mesh.verts.len());
    for v in &mesh.verts {
        let cpid = alloc();
        let vpid = alloc();
        s.push_str(&format!("#{cpid}=CARTESIAN_POINT('',({:.8},{:.8},{:.8}));\n", v.x, v.y, v.z));
        s.push_str(&format!("#{vpid}=VERTEX_POINT('',#{cpid});\n"));
        cp_ids.push(cpid);
        vp_ids.push(vpid);
    }

    // Expand non-planar n-gons into planar triangles so every STEP ADVANCED_FACE lies on a true plane.
    let mut planar_faces: Vec<Vec<usize>> = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 {
            continue;
        }
        if n == 3 {
            planar_faces.push(f.verts.to_vec());
            continue;
        }
        let fnrm = mesh.face_normal(fi);
        let p0 = mesh.verts[f.verts[0]];
        let max_dev = f.verts[1..]
            .iter()
            .map(|&vi| (mesh.verts[vi] - p0).dot(fnrm).abs())
            .fold(0.0_f64, f64::max);
        if fnrm.len_sq() >= 0.5 && max_dev <= 1e-6 {
            planar_faces.push(f.verts.to_vec());
        } else {
            for [a, b, c] in mesh.triangulate_face(fi) {
                planar_faces.push(vec![a, b, c]);
            }
        }
    }

    // 2. Deduplicated undirected edges -> LINE + EDGE_CURVE (oriented min_v -> max_v)
    let mut edge_map: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    for fv in &planar_faces {
        let n = fv.len();
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if !edge_map.contains_key(&key) {
                let diff = mesh.verts[key.1] - mesh.verts[key.0];
                let d = if diff.len_sq() > 1e-24 {
                    diff.normalized()
                } else {
                    Vec3::X
                };
                let dir_id = alloc();
                let vec_id = alloc();
                let line_id = alloc();
                let ec_id = alloc();
                s.push_str(&format!("#{dir_id}=DIRECTION('',({:.8},{:.8},{:.8}));\n", d.x, d.y, d.z));
                s.push_str(&format!("#{vec_id}=VECTOR('',#{dir_id},1.0);\n"));
                s.push_str(&format!("#{line_id}=LINE('',#{},#{vec_id});\n", cp_ids[key.0]));
                s.push_str(&format!(
                    "#{ec_id}=EDGE_CURVE('',#{},#{},#{line_id},.T.);\n",
                    vp_ids[key.0], vp_ids[key.1]
                ));
                edge_map.insert(key, ec_id);
            }
        }
    }

    // 3. Faces -> PLANE + EDGE_LOOP + FACE_OUTER_BOUND + ADVANCED_FACE
    let mut face_ids = Vec::with_capacity(planar_faces.len());
    for fv in &planar_faces {
        let n = fv.len();
        if n < 3 {
            continue;
        }
        let v0 = mesh.verts[fv[0]];
        let mut nsum = Vec3::ZERO;
        for k in 1..(n - 1) {
            nsum = nsum + (mesh.verts[fv[k]] - v0).cross(mesh.verts[fv[k + 1]] - v0);
        }
        let fnrm = nsum.normalized();
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let mut ref_dir = None;
        for i in 0..n {
            let edge = mesh.verts[fv[(i + 1) % n]] - mesh.verts[fv[i]];
            let ortho = edge - fnrm * edge.dot(fnrm);
            if ortho.len_sq() > 1e-20 {
                ref_dir = Some(ortho.normalized());
                break;
            }
        }
        let ref_dir = ref_dir.unwrap_or_else(|| {
            let fallback = if fnrm.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            fnrm.cross(fallback).normalized()
        });
        let mut oe_ids = Vec::with_capacity(n);
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u == v {
                continue;
            }
            let (key, same_sense) = if u < v { ((u, v), ".T.") } else { ((v, u), ".F.") };
            let ec_id = edge_map[&key];
            let oe_id = alloc();
            s.push_str(&format!("#{oe_id}=ORIENTED_EDGE('',*,*,#{ec_id},{same_sense});\n"));
            oe_ids.push(oe_id);
        }
        if oe_ids.len() < 3 {
            continue;
        }
        let el_id = alloc();
        let oe_list: Vec<String> = oe_ids.iter().map(|id| format!("#{id}")).collect();
        s.push_str(&format!("#{el_id}=EDGE_LOOP('',({}));\n", oe_list.join(",")));
        let fb_id = alloc();
        s.push_str(&format!("#{fb_id}=FACE_OUTER_BOUND('',#{el_id},.T.);\n"));
        let n_dir = alloc();
        let r_dir = alloc();
        let ax_id = alloc();
        let pl_id = alloc();
        let af_id = alloc();
        s.push_str(&format!("#{n_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", fnrm.x, fnrm.y, fnrm.z));
        s.push_str(&format!("#{r_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", ref_dir.x, ref_dir.y, ref_dir.z));
        s.push_str(&format!("#{ax_id}=AXIS2_PLACEMENT_3D('',#{},#{n_dir},#{r_dir});\n", cp_ids[fv[0]]));
        s.push_str(&format!("#{pl_id}=PLANE('',#{ax_id});\n"));
        s.push_str(&format!("#{af_id}=ADVANCED_FACE('',(#{fb_id}),#{pl_id},.T.);\n"));
        face_ids.push(af_id);
    }

    let sh_id = alloc();
    let msb_id = alloc();
    let rep_id = alloc();
    let sdr_id = alloc();
    let f_list: Vec<String> = face_ids.iter().map(|id| format!("#{id}")).collect();
    s.push_str(&format!("#{sh_id}=CLOSED_SHELL('',({}));\n", f_list.join(",")));
    s.push_str(&format!("#{msb_id}=MANIFOLD_SOLID_BREP('forma_solid',#{sh_id});\n"));
    s.push_str(&format!("#{rep_id}=ADVANCED_BREP_SHAPE_REPRESENTATION('forma_part',(#{msb_id}),#13);\n"));
    s.push_str(&format!("#{sdr_id}=SHAPE_DEFINITION_REPRESENTATION(#8,#{rep_id});\n"));
    s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(s.into_bytes())
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) planar-face manifold solid (`.step` / `.stp`).
pub fn write_step(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_step_with_unit(mesh, path, Unit::Meter)
}

/// Export a PolyMesh to a faceted STEP file declaring `unit`.
pub fn write_step_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let bytes = write_step_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes,
/// treating model coordinates as metres.
pub fn export_mesh_bytes(mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
    export_mesh_bytes_with_unit(mesh, ext, Unit::Meter)
}

/// Export by extension string into memory bytes for a model authored in `unit`.
///
/// - `3mf` / `step` / `stp`: coordinates are kept in model units and the unit is declared in the file.
/// - `glb`: glTF is defined in metres, so positions are scaled from `unit` to metres.
/// - `obj` / `stl`: no unit field exists; coordinates are written in model units (slicers read STL as mm).
pub fn export_mesh_bytes_with_unit(mesh: &PolyMesh, ext: &str, unit: Unit) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_with_unit(mesh, true, unit),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes_with_unit(mesh, unit),
        "step" | "stp" => write_step_bytes_with_unit(mesh, unit),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step)"
        )),
    }
}

/// Convert glTF 2.0 binary (`.glb`) bytes into a native Blender `.blend` file via Blender CLI.
///
/// Locates Blender via `BLENDER_BIN`, then `blender` on `PATH`, and on macOS falls back to
/// `/Applications/Blender.app/Contents/MacOS/Blender`.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_blend_from_glb_bytes(glb_bytes: &[u8], out: &Path) -> Result<(), String> {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let abs_out = if out.is_absolute() {
        out.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current dir: {e}"))?
            .join(out)
    };
    if let Some(parent) = abs_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
        }
    }

    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_glb = std::env::temp_dir().join(format!(
        "forma_blend_bridge_{}_{}.glb",
        std::process::id(),
        seq
    ));
    std::fs::write(&tmp_glb, glb_bytes)
        .map_err(|e| format!("write temp glb {}: {e}", tmp_glb.display()))?;

    let py = format!(
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
         bpy.ops.import_scene.gltf(filepath={:?}); \
         bpy.ops.wm.save_as_mainfile(filepath={:?})",
        tmp_glb.to_string_lossy(),
        abs_out.to_string_lossy()
    );

    let candidates: Vec<String> = match std::env::var("BLENDER_BIN") {
        Ok(v) if !v.trim().is_empty() => vec![v],
        _ => {
            let mut list = vec!["blender".to_string()];
            #[cfg(target_os = "macos")]
            list.push("/Applications/Blender.app/Contents/MacOS/Blender".to_string());
            list
        }
    };

    let timeout_secs: u64 = std::env::var("BLENDER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60)
        .clamp(5, 600);
    let timeout = std::time::Duration::from_secs(timeout_secs);

    let mut last_not_found = false;
    let mut result = None;
    for bin in &candidates {
        match Command::new(bin)
            .args(["--background", "--factory-startup", "--python-expr", &py])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                let start = std::time::Instant::now();
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            let output = child.wait_with_output().map_err(|e| {
                                let _ = std::fs::remove_file(&tmp_glb);
                                format!("failed to read Blender bridge output ({bin}): {e}")
                            })?;
                            result = Some((bin.as_str(), output));
                            break;
                        }
                        Ok(None) => {
                            if start.elapsed() >= timeout {
                                let _ = child.kill();
                                let _ = child.wait();
                                let _ = std::fs::remove_file(&tmp_glb);
                                return Err(format!(
                                    "Blender .blend export timed out after {timeout_secs}s ({bin})"
                                ));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                        Err(e) => {
                            let _ = child.kill();
                            let _ = child.wait();
                            let _ = std::fs::remove_file(&tmp_glb);
                            return Err(format!("failed waiting on Blender bridge ({bin}): {e}"));
                        }
                    }
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                last_not_found = true;
                continue;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_glb);
                return Err(format!("failed to invoke Blender bridge ({bin}): {e}"));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_glb);

    let Some((bin, output)) = result else {
        let tried = candidates.join(", ");
        let hint = if last_not_found {
            "install Blender or set BLENDER_BIN=/path/to/blender"
        } else {
            "set BLENDER_BIN=/path/to/blender"
        };
        return Err(format!(
            "Blender executable not found for .blend export (tried: {tried}; {hint})"
        ));
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() { stdout.trim() } else { stderr.trim() };
        return Err(format!("Blender .blend export failed ({bin}): {detail}"));
    }
    Ok(())
}

/// Export a PolyMesh to a Blender `.blend` file via the optional Blender CLI bridge.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_blend_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let glb_bytes = write_glb_bytes_with_unit(mesh, true, unit)?;
    write_blend_from_glb_bytes(&glb_bytes, path)
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp, and .blend on native),
/// treating model coordinates as metres.
pub fn export_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    export_mesh_with_unit(mesh, path, Unit::Meter)
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp, and .blend on native)
/// for a model authored in `unit` (see [`export_mesh_bytes_with_unit`] for per-format behaviour).
pub fn export_mesh_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_glb_with_unit(mesh, path, true, unit),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf_with_unit(mesh, path, unit),
        "step" | "stp" => write_step_with_unit(mesh, path, unit),
        #[cfg(not(target_arch = "wasm32"))]
        "blend" => write_blend_with_unit(mesh, path, unit),
        _ => {
            #[cfg(not(target_arch = "wasm32"))]
            let supported = ".glb, .obj, .stl, .3mf, .step, .blend";
            #[cfg(target_arch = "wasm32")]
            let supported = ".glb, .obj, .stl, .3mf, .step";
            Err(format!("unsupported export extension '.{ext}' (supported: {supported})"))
        }
    }
}
