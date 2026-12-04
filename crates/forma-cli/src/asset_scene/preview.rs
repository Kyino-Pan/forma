//! Orthographic base-color preview of the active glTF scene.
use super::document::{number, offset, slice, Document, Result};
use forma_core::import::{mat4_identity, mat4_mul, mat4_transform_pt, node_local_matrix};
use forma_core::math::{Aabb, Vec3};
use serde_json::Value;
use std::path::Path;

struct Texture {
    rgb: Vec<u8>,
    w: usize,
    h: usize,
    channels: usize,
}
type Matrix = [[f64; 4]; 4];

impl Document {
    fn instances(&self) -> Result<Vec<(usize, Matrix)>> {
        let scene = self.root["scene"].as_u64().unwrap_or(0) as usize;
        let roots = self.root["scenes"][scene]["nodes"]
            .as_array()
            .ok_or("missing scene roots")?;
        let mut pending = Vec::new();
        for r in roots {
            pending.push((r.as_u64().ok_or("invalid root")? as usize, mat4_identity()));
        }
        let mut out = vec![];
        let mut visited = std::collections::HashSet::new();
        while let Some((i, parent)) = pending.pop() {
            let n = self.nodes()?.get(i).ok_or("invalid node index")?;
            if !visited.insert(i) {
                return Err("repeated node in scene hierarchy".into());
            }
            let world = mat4_mul(&parent, &node_local_matrix(n));
            if let Some(m) = n["mesh"].as_u64() {
                out.push((m as usize, world));
            }
            if let Some(ch) = n["children"].as_array() {
                for c in ch {
                    pending.push((c.as_u64().ok_or("invalid child")? as usize, world));
                }
            }
        }
        Ok(out)
    }

    fn texture(&self, base: &Value, size: usize) -> Result<Option<Texture>> {
        let Some(id) = base.get("index") else {
            return Ok(None);
        };
        if base["texCoord"].as_u64().unwrap_or(0) != 0 || base.get("extensions").is_some() {
            return Err("preview requires untransformed TEXCOORD_0".into());
        }
        let t = &self.root["textures"][id.as_u64().ok_or("invalid texture")? as usize];
        let im = &self.root["images"][number(t, "source")?];
        if im["mimeType"] != "image/jpeg" {
            return Err("native scene preview supports embedded JPEG base-color images".into());
        }
        let v = &self.root["bufferViews"][number(im, "bufferView")?];
        if number(v, "buffer")? != 0 {
            return Err("texture must be embedded".into());
        }
        let data = slice(&self.bin, offset(v)?, number(v, "byteLength")?)?;
        let mut dec = jpeg_decoder::Decoder::new(data);
        dec.set_max_decoding_buffer_size(128 << 20);
        dec.scale(size as u16, size as u16)
            .map_err(|e| e.to_string())?;
        let rgb = dec.decode().map_err(|e| e.to_string())?;
        let info = dec.info().ok_or("invalid JPEG")?;
        let channels = match info.pixel_format {
            jpeg_decoder::PixelFormat::RGB24 => 3,
            jpeg_decoder::PixelFormat::L8 => 1,
            _ => return Err("unsupported JPEG pixel format".into()),
        };
        Ok(Some(Texture {
            rgb,
            w: info.width as usize,
            h: info.height as usize,
            channels,
        }))
    }

    pub fn preview(&self, path: &Path, size: usize) -> Result<()> {
        let instances = self.instances()?;
        let mut bounds = Aabb::empty();
        for (mi, world) in &instances {
            for p in self.root["meshes"][*mi]["primitives"]
                .as_array()
                .ok_or("invalid mesh")?
            {
                let pos = self.accessor(&p["attributes"]["POSITION"], "VEC3")?;
                for i in 0..pos.count {
                    let pt = pos.vector::<3>(i)?;
                    bounds.include(mat4_transform_pt(
                        world,
                        Vec3::from_array(pt.map(f64::from)),
                    ));
                }
            }
        }
        if !bounds.is_valid() {
            return Err("scene is empty".into());
        }
        let span = bounds.size().x.max(bounds.size().y).max(1e-9);
        let scale = 0.94 * size as f64 / span;
        let center = bounds.center();
        let mut rgb = vec![235; size * size * 3];
        let mut depth = vec![f32::NEG_INFINITY; size * size];
        for (mi, world) in instances {
            for p in self.root["meshes"][mi]["primitives"].as_array().unwrap() {
                if p["mode"].as_u64().unwrap_or(4) != 4 {
                    return Err("preview requires triangles".into());
                }
                let pos = self.accessor(&p["attributes"]["POSITION"], "VEC3")?;
                let uv = p["attributes"]
                    .get("TEXCOORD_0")
                    .map(|a| self.accessor(a, "VEC2"))
                    .transpose()?;
                if uv.as_ref().is_some_and(|a| a.count != pos.count) {
                    return Err("UV count mismatch".into());
                }
                let pbr = p["material"]
                    .as_u64()
                    .map(|i| &self.root["materials"][i as usize]["pbrMetallicRoughness"])
                    .unwrap_or(&Value::Null);
                let tex = self.texture(&pbr["baseColorTexture"], size)?;
                let factor = [0, 1, 2].map(|i| {
                    pbr["baseColorFactor"][i]
                        .as_f64()
                        .unwrap_or(1.)
                        .clamp(0., 1.) as f32
                });
                let mut verts = Vec::with_capacity(pos.count);
                for i in 0..pos.count {
                    let xyz = pos.vector::<3>(i)?;
                    let v =
                        mat4_transform_pt(&world, Vec3::from_array(xyz.map(f64::from))) - center;
                    let uv = match &uv {
                        Some(a) => a.vector(i)?,
                        None => [0., 0.],
                    };
                    verts.push([
                        (v.x * scale + size as f64 * 0.5) as f32,
                        (-v.y * scale + size as f64 * 0.5) as f32,
                        v.z as f32,
                        uv[0],
                        uv[1],
                    ]);
                }
                let ix = p
                    .get("indices")
                    .map(|a| self.accessor(a, "SCALAR"))
                    .transpose()?;
                let count = ix.as_ref().map_or(pos.count, |a| a.count);
                if count % 3 != 0 {
                    return Err("invalid triangle count".into());
                }
                for i in (0..count).step_by(3) {
                    let mut tri = [[0.; 5]; 3];
                    for j in 0..3 {
                        let k = match &ix {
                            Some(a) => a.index(i + j)?,
                            None => i + j,
                        };
                        tri[j] = *verts.get(k).ok_or("index out of bounds")?;
                    }
                    raster(tri, size, &mut rgb, &mut depth, tex.as_ref(), factor);
                }
            }
        }
        let png = forma_core::render::encode_png_rgb(size as u32, size as u32, &rgb);
        super::document::write_atomic(path, |out| std::io::Write::write_all(out, &png))
    }
}

fn raster(
    [a, b, c]: [[f32; 5]; 3],
    size: usize,
    rgb: &mut [u8],
    depth: &mut [f32],
    tex: Option<&Texture>,
    factor: [f32; 3],
) {
    let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if area.abs() < 1e-8 {
        return;
    }
    let lim = (size - 1) as f32;
    let bound = |i: usize| {
        (
            (a[i].min(b[i]).min(c[i]) - 0.5_f32).ceil().clamp(0., lim) as usize,
            (a[i].max(b[i]).max(c[i]) - 0.5_f32).floor().clamp(0., lim) as usize,
        )
    };
    let (x0, x1) = bound(0);
    let (y0, y1) = bound(1);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - a[0];
            let dy = y as f32 + 0.5 - a[1];
            let v = (dx * (c[1] - a[1]) - dy * (c[0] - a[0])) / area;
            let w = ((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) / area;
            let u = 1. - v - w;
            if u < 0. || v < 0. || w < 0. {
                continue;
            }
            let pi = y * size + x;
            let z = u * a[2] + v * b[2] + w * c[2];
            if z <= depth[pi] {
                continue;
            }
            depth[pi] = z;
            let color = if let Some(t) = tex {
                let coord = |k: usize, n: usize| {
                    (((a[k] * u + b[k] * v + c[k] * w).rem_euclid(1.) * n as f32) as usize)
                        .min(n - 1)
                };
                let i = (coord(4, t.h) * t.w + coord(3, t.w)) * t.channels;
                [0, 1, 2].map(|k| t.rgb[i + k.min(t.channels - 1)])
            } else {
                [255; 3]
            };
            for k in 0..3 {
                rgb[pi * 3 + k] = (color[k] as f32 * factor[k].powf(1. / 2.2)).round() as u8;
            }
        }
    }
}
