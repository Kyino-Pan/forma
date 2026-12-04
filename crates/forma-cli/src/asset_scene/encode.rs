use super::document::{number, offset, slice, Document, Result};
use super::edit::{barycentric, Surface};
use forma_core::{math::Vec3, PolyMesh};
use meshopt_rs::{
    index::buffer::{encode_index_buffer, encode_index_buffer_bound},
    vertex::buffer::{encode_vertex_buffer, encode_vertex_buffer_bound},
};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};

fn append(bytes: &mut Vec<u8>, data: &[u8]) -> usize {
    bytes.resize((bytes.len() + 3) & !3, 0);
    let off = bytes.len();
    bytes.extend_from_slice(data);
    off
}

fn packed<const N: usize>(data: &[[u8; N]]) -> Result<Vec<u8>> {
    let mut blob = vec![0; encode_vertex_buffer_bound(data.len(), N)];
    let len = encode_vertex_buffer(&mut blob, data, Default::default())
        .ok_or("attribute encoding failed")?;
    blob.truncate(len);
    Ok(blob)
}

struct Geometry {
    pos: Vec<[u8; 12]>,
    normals: Vec<[u8; 4]>,
    uv: Vec<[u8; 8]>,
    ix: Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
}

impl Geometry {
    fn build(mesh: &PolyMesh, source: &Surface, subdivided: bool) -> Result<Self> {
        let mut g = Self {
            pos: vec![],
            normals: vec![],
            uv: vec![],
            ix: vec![],
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        };
        let mut welded = HashMap::new();
        let mut smooth = vec![Vec3::ZERO; mesh.verts.len()];
        if subdivided {
            for (i, f) in mesh.faces.iter().enumerate() {
                let n = mesh.face_normal(i);
                for &v in &f.verts {
                    smooth[v] = smooth[v] + n;
                }
            }
        }
        for (fi, face) in mesh.faces.iter().enumerate() {
            let parent = face
                .lineage
                .checked_sub(1)
                .map(|v| v as usize)
                .filter(|&i| i < source.mesh.faces.len());
            let normal = mesh.face_normal(fi);
            let mut ids = Vec::with_capacity(face.verts.len());
            for (corner, &vi) in face.verts.iter().enumerate() {
                let p = mesh.verts[vi];
                let pos = [p.x as f32, p.z as f32, -p.y as f32];
                let mut n = if subdivided {
                    smooth[vi].normalized()
                } else {
                    normal
                };
                let mut uv = face
                    .uvs
                    .get(corner)
                    .copied()
                    .unwrap_or_else(|| forma_core::export::triplanar_uv(p, normal));
                if let Some(id) = parent.filter(|_| !subdivided) {
                    let src = &source.mesh.faces[id];
                    let [a, b, c] = [0, 1, 2].map(|k| source.mesh.verts[src.verts[k]]);
                    let weights = barycentric(p, a, b, c);
                    if src.uvs.len() == 3 {
                        uv = [0, 1].map(|axis| {
                            (0..3)
                                .map(|k| weights[k] * src.uvs[k][axis] as f64)
                                .sum::<f64>() as f32
                        });
                    }
                    if let Some(ns) = source.normals.get(id) {
                        let s = [0, 1, 2].map(|axis| {
                            (0..3).map(|k| weights[k] * ns[k][axis] as f64).sum::<f64>()
                        });
                        n = Vec3::new(s[0], -s[2], s[1]).normalized();
                    }
                }
                let normal =
                    [n.x, n.z, -n.y, 0.].map(|v| (v.clamp(-1., 1.) * 127.).round() as i8 as u8);
                let id = *welded
                    .entry((vi, normal, uv.map(f32::to_bits)))
                    .or_insert_with(|| {
                        let id = g.pos.len() as u32;
                        let mut coords = [0; 12];
                        for i in 0..3 {
                            coords[i * 4..i * 4 + 4].copy_from_slice(&pos[i].to_le_bytes());
                            g.min[i] = g.min[i].min(pos[i]);
                            g.max[i] = g.max[i].max(pos[i]);
                        }
                        g.pos.push(coords);
                        g.normals.push(normal);
                        let mut tex = [0; 8];
                        tex[..4].copy_from_slice(&uv[0].to_le_bytes());
                        tex[4..].copy_from_slice(&uv[1].to_le_bytes());
                        g.uv.push(tex);
                        id
                    });
                ids.push(id);
            }
            // Kernel operations here emit triangles or convex Catmull-Clark quads.
            for k in 1..ids.len() - 1 {
                g.ix.extend([ids[0], ids[k], ids[k + 1]]);
            }
        }
        if g.ix.is_empty() {
            return Err("edit produced an empty mesh".into());
        }
        Ok(g)
    }
}

impl Document {
    fn stream(
        &mut self,
        data: &[u8],
        count: usize,
        stride: usize,
        mode: &str,
        mut accessor: Value,
    ) -> Result<usize> {
        let off = append(&mut self.bin, data);
        let fallback = self.root["buffers"]
            .as_array()
            .ok_or("missing buffers")?
            .iter()
            .position(|v| v["extensions"]["EXT_meshopt_compression"]["fallback"] == true);
        let fb = if let Some(i) = fallback {
            i
        } else {
            let b = self.root["buffers"].as_array_mut().unwrap();
            let i = b.len();
            b.push(
                json!({"byteLength":0,"extensions":{"EXT_meshopt_compression":{"fallback":true}}}),
            );
            i
        };
        let virtual_off = (number(&self.root["buffers"][fb], "byteLength")? + 3) & !3;
        let len = count * stride;
        self.root["buffers"][fb]["byteLength"] = json!(virtual_off + len);
        let mut v = json!({"buffer":fb,"byteOffset":virtual_off,"byteLength":len,"extensions":{"EXT_meshopt_compression":{"buffer":0,"byteOffset":off,"byteLength":data.len(),"byteStride":stride,"count":count,"mode":mode}}});
        if mode == "ATTRIBUTES" {
            v["byteStride"] = json!(stride);
            v["target"] = json!(34962);
        } else {
            v["target"] = json!(34963);
        }
        let views = self.root["bufferViews"]
            .as_array_mut()
            .ok_or("missing bufferViews")?;
        accessor["bufferView"] = json!(views.len());
        accessor["count"] = json!(count);
        views.push(v);
        let acc = self.root["accessors"]
            .as_array_mut()
            .ok_or("missing accessors")?;
        let i = acc.len();
        acc.push(accessor);
        Ok(i)
    }

    pub fn replace_surface(
        &mut self,
        node: usize,
        source: &Surface,
        mesh: &PolyMesh,
        subdivided: bool,
    ) -> Result<()> {
        self.index_cache.get_mut().take();
        let g = Geometry::build(mesh, source, subdivided)?;
        for (field, name) in [
            ("extensionsUsed", "EXT_meshopt_compression"),
            ("extensionsRequired", "EXT_meshopt_compression"),
            ("extensionsUsed", "KHR_mesh_quantization"),
            ("extensionsRequired", "KHR_mesh_quantization"),
        ] {
            if self.root.get(field).is_none() {
                self.root[field] = json!([]);
            }
            let a = self.root[field]
                .as_array_mut()
                .ok_or("invalid extension list")?;
            if !a.iter().any(|v| v == name) {
                a.push(json!(name));
            }
        }
        let pos = self.stream(
            &packed(&g.pos)?,
            g.pos.len(),
            12,
            "ATTRIBUTES",
            json!({"type":"VEC3","componentType":5126,"min":g.min,"max":g.max}),
        )?;
        let norm = self.stream(
            &packed(&g.normals)?,
            g.normals.len(),
            4,
            "ATTRIBUTES",
            json!({"type":"VEC3","componentType":5120,"normalized":true}),
        )?;
        let uv = self.stream(
            &packed(&g.uv)?,
            g.uv.len(),
            8,
            "ATTRIBUTES",
            json!({"type":"VEC2","componentType":5126}),
        )?;
        let mut data = vec![0; encode_index_buffer_bound(g.ix.len(), g.pos.len())];
        let len = encode_index_buffer(&mut data, &g.ix, Default::default())
            .ok_or("index encoding failed")?;
        let ix = self.stream(
            &data[..len],
            g.ix.len(),
            4,
            "TRIANGLES",
            json!({"type":"SCALAR","componentType":5125}),
        )?;
        let old = number(&self.root["nodes"][node], "mesh")?;
        let mut m = self.root["meshes"][old].clone();
        let p = &mut m["primitives"][0];
        p["indices"] = json!(ix);
        p["attributes"] = json!({"POSITION":pos,"NORMAL":norm,"TEXCOORD_0":uv});
        let shared = self
            .nodes()?
            .iter()
            .filter(|n| n["mesh"].as_u64() == Some(old as u64))
            .count()
            > 1;
        if shared {
            let meshes = self.root["meshes"].as_array_mut().unwrap();
            let mi = meshes.len();
            meshes.push(m);
            self.root["nodes"][node]["mesh"] = json!(mi);
        } else {
            self.root["meshes"][old] = m;
        }
        self.root["buffers"][0]["byteLength"] = json!(self.bin.len());
        self.compact_static()
    }

    // Reclaim replaced streams on subsequent edits. Unknown extensions and animations
    // can hold additional references, so retain their original buffer/accessor indices.
    fn compact_static(&mut self) -> Result<()> {
        if ["animations", "skins"]
            .iter()
            .any(|k| self.root.get(k).is_some())
            || self.root["extensionsUsed"].as_array().is_some_and(|a| {
                a.iter()
                    .any(|v| v != "EXT_meshopt_compression" && v != "KHR_mesh_quantization")
            })
        {
            return Ok(());
        }
        let mut acc = BTreeSet::new();
        for m in self.root["meshes"].as_array().ok_or("missing meshes")? {
            for p in m["primitives"].as_array().ok_or("missing primitives")? {
                if p.get("targets").is_some() {
                    return Ok(());
                }
                if let Some(ix) = p["indices"].as_u64() {
                    acc.insert(ix as usize);
                }
                for v in p["attributes"]
                    .as_object()
                    .ok_or("invalid attributes")?
                    .values()
                {
                    acc.insert(v.as_u64().ok_or("invalid attribute")? as usize);
                }
            }
        }
        let mut views = BTreeSet::new();
        let mut new_acc = Vec::new();
        let mut aid = HashMap::new();
        for old in acc {
            let a = self.root["accessors"].get(old).ok_or("invalid accessor")?;
            if a.get("sparse").is_some() {
                return Ok(());
            }
            views.insert(number(a, "bufferView")?);
            aid.insert(old, new_acc.len());
            new_acc.push(a.clone());
        }
        if let Some(images) = self.root["images"].as_array() {
            for im in images {
                if let Some(v) = im["bufferView"].as_u64() {
                    views.insert(v as usize);
                }
            }
        }
        let mut vid = HashMap::new();
        let mut new_views = Vec::new();
        let mut bin = Vec::new();
        let mut virtual_size = 0;
        for old in views {
            let mut v = self.root["bufferViews"]
                .get(old)
                .ok_or("invalid view")?
                .clone();
            if number(&v, "buffer")? == 0 {
                let data = slice(&self.bin, offset(&v)?, number(&v, "byteLength")?)?;
                v["byteOffset"] = json!(append(&mut bin, data));
            } else if v["extensions"].get("EXT_meshopt_compression").is_some() {
                virtual_size = (virtual_size + 3) & !3;
                v["byteOffset"] = json!(virtual_size);
                virtual_size += number(&v, "byteLength")?;
            } else {
                return Ok(());
            }
            if let Some(x) = v
                .get_mut("extensions")
                .and_then(|e| e.get_mut("EXT_meshopt_compression"))
            {
                if number(x, "buffer")? != 0 {
                    return Ok(());
                }
                let data = slice(&self.bin, offset(x)?, number(x, "byteLength")?)?;
                x["byteOffset"] = json!(append(&mut bin, data));
            }
            vid.insert(old, new_views.len());
            new_views.push(v);
        }
        for a in &mut new_acc {
            a["bufferView"] = json!(vid[&number(a, "bufferView")?]);
        }
        for m in self.root["meshes"].as_array_mut().unwrap() {
            for p in m["primitives"].as_array_mut().unwrap() {
                if let Some(i) = p["indices"].as_u64() {
                    p["indices"] = json!(aid[&(i as usize)]);
                }
                for v in p["attributes"].as_object_mut().unwrap().values_mut() {
                    *v = json!(aid[&(v.as_u64().unwrap() as usize)]);
                }
            }
        }
        if let Some(images) = self.root["images"].as_array_mut() {
            for im in images {
                if let Some(v) = im["bufferView"].as_u64() {
                    im["bufferView"] = json!(vid[&(v as usize)]);
                }
            }
        }
        self.root["accessors"] = Value::Array(new_acc);
        self.root["bufferViews"] = Value::Array(new_views);
        self.root["buffers"][0]["byteLength"] = json!(bin.len());
        for b in self.root["buffers"].as_array_mut().unwrap() {
            if b["extensions"]["EXT_meshopt_compression"]["fallback"] == true {
                b["byteLength"] = json!(virtual_size);
            }
        }
        self.bin = bin;
        Ok(())
    }
}
